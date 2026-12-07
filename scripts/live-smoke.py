"""Opt-in paid-provider smoke. Never reads the project .env."""

import argparse
import base64
import io
import json
import os
import wave
from pathlib import Path

from voice_agent import Options, Settings, Studio
from voice_agent.errors import StudioError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--llm", choices=["openrouter", "custom", "mock"], default="openrouter")
    parser.add_argument("--tts", choices=["azure", "tone"], default="azure")
    parser.add_argument("--language", choices=["en", "hi"], default="en")
    parser.add_argument("--authorize-live-charges", action="store_true")
    args = parser.parse_args()
    if not args.authorize_live_charges:
        parser.error("Explicit authorization for billed provider calls is required.")
    if args.llm == "mock" and args.tts == "tone":
        parser.error("Select at least one live provider.")
    fields = {
        "openrouter": ["openrouter_api_key", "openrouter_models"],
        "custom": ["custom_llm_base_url", "custom_llm_allowed_host", "custom_llm_model"],
        "mock": [],
    }[args.llm]
    if args.tts == "azure":
        fields += ["azure_speech_key", "azure_speech_region"]
    config = {key: os.environ.get("PLUG_PLAY_TEST_" + key.upper()) for key in fields}
    if not all(config.values()):
        parser.error("Set newly authorized PLUG_PLAY_TEST_* provider settings.")
    if args.llm == "custom":
        key = os.environ.get("PLUG_PLAY_TEST_CUSTOM_LLM_API_KEY")
        if key:
            config["custom_llm_api_key"] = key
    settings = Settings.model_validate(config)
    with args.audio.open("rb") as audio:
        source = audio.read(settings.max_upload_bytes + 1)
    try:
        with Studio(settings) as studio:
            result = studio.process(
                studio.sessions.create(),
                Options(stt="whisper", llm=args.llm, tts=args.tts, language=args.language),
                audio=source,
            )
        try:
            with wave.open(io.BytesIO(base64.b64decode(result["audio_b64"], validate=True))) as wav:
                frames = wav.getnframes()
                duration = frames / wav.getframerate()
                if (
                    not frames
                    or len(wav.readframes(frames)) != frames * wav.getnchannels() * wav.getsampwidth()
                ):
                    raise ValueError("Truncated or empty WAV")
        except (EOFError, ValueError, wave.Error) as exc:
            raise StudioError(
                502, "invalid_smoke_audio", "The smoke did not return a complete WAV."
            ) from exc
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "n": 1,
                    "successes": 1,
                    "failures": 0,
                    "providers": result["providers"],
                    "timings_ms": result["timings_ms"],
                    "audio_seconds": round(duration, 3),
                }
            )
        )
    except StudioError as exc:
        print(json.dumps({"status": "FAIL", "n": 1, "successes": 0, "failures": 1, "error": exc.code}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
