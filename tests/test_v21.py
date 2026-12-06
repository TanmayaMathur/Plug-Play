import io
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from voice_agent import Options, Settings, Studio, offline_tts
from voice_agent.audio import wav
from voice_agent.errors import StudioError
from voice_agent.web import create_app


def test_windows_speech_voices_and_wav(monkeypatch):
    voices = {"Reader EN": "en-US", "Reader HI": "hi-IN"}
    pcm = wav(bytes(100))
    tts = offline_tts.WindowsTTS(voices)
    assert tts.select_voice("auto", "hi") == "Reader HI"
    assert tts.select_voice("Reader EN", "en") == "Reader EN"
    with pytest.raises(StudioError, match="matches"):
        tts.select_voice("Reader EN", "hi")
    monkeypatch.setattr(offline_tts, "_run", lambda *a, **k: pcm)
    assert tts.speak("read this", "Reader EN", "wav") == (pcm, "audio/wav")
    with pytest.raises(StudioError, match="WAV"):
        tts.speak("read this", "Reader EN", "mp3")
    with pytest.raises(StudioError, match="1–3500"):
        tts.speak("", "Reader EN", "wav")
    monkeypatch.setattr(offline_tts, "_run", lambda *a, **k: b"broken")
    with pytest.raises(StudioError, match="invalid WAV"):
        tts.speak("read this", "Reader EN", "wav")


def test_windows_timeout_redacts_provider_detail(monkeypatch):
    monkeypatch.setattr(offline_tts.sys, "platform", "win32")
    monkeypatch.setattr(offline_tts.subprocess, "CREATE_NO_WINDOW", 0, raising=False)

    def fail(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("fixture-content", 1)

    monkeypatch.setattr(offline_tts.subprocess, "run", fail)
    with pytest.raises(StudioError) as error:
        offline_tts._run("fixture")
    assert error.value.code == "offline_timeout"
    assert "fixture-content" not in str(error.value)


def test_local_voice_metadata_and_real_speech():
    voices = offline_tts.list_voices()
    if not voices:
        pytest.skip("No compatible Windows Speech voice on this runner.")
    tts = offline_tts.WindowsTTS(voices)
    voice = tts.select_voice("auto", "auto")
    audio, mime = tts.speak("Plug Play Studio reads this sentence aloud.", voice, "wav")
    assert mime == "audio/wav"
    with wave.open(io.BytesIO(audio)) as source:
        assert source.getnframes() / source.getframerate() > 1
        assert any(source.readframes(source.getnframes()))


def test_cancel_waits_for_active_stage_and_never_commits_turn(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class Slow:
        def complete(self, *_):
            entered.set()
            assert release.wait(5)
            return "unused answer"

    cfg = Settings(whisper_cache=str(tmp_path))
    studio = Studio(cfg)
    studio.providers.llm["mock"] = Slow()
    with TestClient(create_app(cfg, studio), base_url="http://localhost") as client:
        tokens = [
            {"Authorization": "Bearer " + client.post("/v1/sessions").json()["token"]} for _ in range(2)
        ]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.post, "/v1/chat", headers=tokens[0], json={"text": "test"})
            try:
                assert entered.wait(4)
                assert client.get("/v1/session/progress", headers=tokens[0]).json()["stage"] == "llm"
                assert not client.post("/v1/session/cancel", headers=tokens[1]).json()["cancelling"]
                assert client.post("/v1/session/cancel", headers=tokens[0]).json()["cancelling"]
            finally:
                release.set()
            response = pending.result(timeout=5)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "cancelled"
        assert client.get("/v1/session", headers=tokens[0]).json()["history"] == []
        assert client.get("/v1/session/progress", headers=tokens[0]).json()["stage"] is None


def test_unavailable_offline_does_not_substitute_tone(monkeypatch):
    monkeypatch.setattr("voice_agent.providers.list_voices", dict)
    with Studio(Settings()) as studio:
        with pytest.raises(StudioError) as exc:
            studio.synthesize("test", Options(tts="offline"))
        assert exc.value.code == "provider_unavailable"


def test_windows_concurrent_unicode_speech_no_artifacts(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    voices = offline_tts.list_voices()
    english = [v for v, language in voices.items() if language.startswith("en")]
    if not english:
        pytest.skip("No installed English Windows Speech voice.")
    tts = offline_tts.WindowsTTS(voices, rate=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(tts.speak, "Café, tea and £5: ready?", voice, "wav") for voice in english[:2]
        ]
        results = [job.result(timeout=40) for job in jobs]
    assert all(media == "audio/wav" and len(data) > 5000 for data, media in results)
    assert not list(tmp_path.iterdir())


def test_mixed_dns_rejected(monkeypatch):
    import socket

    from voice_agent.security import custom_target

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (0, 0, 0, "", ("8.8.8.8", 443)),
            (0, 0, 0, "", ("::1", 443)),
        ],
    )
    with pytest.raises(StudioError, match="approved"):
        custom_target("https://fixture.test/v1", "fixture.test", False)


def test_provider_refuses_encoded_payload_and_cleartext_auth():
    import httpx

    from voice_agent.providers import ChatProvider, ProviderHTTP

    called = []

    def response(req):
        called.append(req)
        return httpx.Response(200, headers={"content-encoding": "br"}, content=b"fixture")

    http = ProviderHTTP(0.1, httpx.MockTransport(response))
    try:
        with pytest.raises(StudioError) as exc:
            http.post("https://fixture.test/")
        assert exc.value.code == "provider_encoding"
        cfg = Settings(
            custom_llm_base_url="http://localhost:8766",
            custom_llm_allowed_host="localhost",
            custom_llm_allow_loopback=True,
            custom_llm_api_key="fixture-key",
        )
        with pytest.raises(StudioError) as exc:
            ChatProvider(http, cfg, "custom").complete([], "fixture-model", 0, 10)
        assert exc.value.code == "insecure_endpoint"
        assert len(called) == 1
    finally:
        http.close()
