"""Windows SAPI through the system System.Speech assembly, with no cloud calls."""

import base64
import io
import json
import os
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path

from .errors import StudioError

_INIT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
"""
_VOICES = (
    _INIT
    + r"""
try {
    $rows = @($speaker.GetInstalledVoices() | Where-Object Enabled |
        ForEach-Object { @{name = $_.VoiceInfo.Name; language = $_.VoiceInfo.Culture.Name} })
    ConvertTo-Json -InputObject $rows -Compress
} finally { $speaker.Dispose() }
"""
)
_SPEAK = (
    _INIT
    + r"""
$buffer = [System.IO.MemoryStream]::new()
try {
    $data = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $speaker.SelectVoice([string]$data.voice)
    $speaker.Rate = [int]$data.rate
    $speaker.SetOutputToWaveStream($buffer)
    $speaker.Speak([string]$data.text)
    $speaker.SetOutputToNull()
    $bytes = $buffer.ToArray()
    $out = [Console]::OpenStandardOutput()
    $out.Write($bytes, 0, $bytes.Length)
    $out.Flush()
} finally {
    $speaker.Dispose()
    $buffer.Dispose()
}
"""
)


def _run(script: str, stdin: bytes = b"", *, timeout: float = 10) -> bytes:
    if sys.platform != "win32":
        raise StudioError(503, "offline_unavailable", "Windows Speech is unavailable on this system.")
    exe = (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    try:
        result = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            input=stdin,
            capture_output=True,
            timeout=timeout,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as exc:
        raise StudioError(504, "offline_timeout", "Windows Speech timed out.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise StudioError(
            502, "offline_failure", "Windows Speech could not complete synthesis."
        ) from exc
    return result.stdout


@lru_cache(maxsize=1)
def list_voices() -> dict[str, str]:
    try:
        result = json.loads(_run(_VOICES, timeout=5).decode("utf-8-sig"))
        return {
            row["name"]: row["language"]
            for row in result
            if isinstance(row.get("name"), str) and isinstance(row.get("language"), str)
        }
    except (StudioError, ValueError, TypeError, AttributeError):
        return {}


class WindowsTTS:
    def __init__(self, voices: dict[str, str], rate: int = 0):
        self.voices = voices.copy()
        self.rate = rate

    def select_voice(self, voice: str, language: str) -> str:
        matching = [
            name
            for name, locale in self.voices.items()
            if language == "auto" or locale.split("-")[0].lower() == language
        ]
        if voice == "auto" and matching:
            return matching[0]
        if voice in matching:
            return voice
        raise StudioError(
            422, "offline_voice", "No installed offline voice matches that language and selection."
        )

    def speak(self, text: str, voice: str, fmt: str) -> tuple[bytes, str]:
        if voice not in self.voices or fmt != "wav":
            raise StudioError(422, "offline_voice", "Select an installed offline voice and WAV output.")
        if not text.strip() or len(text) > 3500:
            raise StudioError(422, "offline_text", "Offline synthesis requires 1–3500 characters.")
        audio = _run(
            _SPEAK,
            json.dumps({"text": text, "voice": voice, "rate": self.rate}).encode("utf-8"),
            timeout=35,
        )
        try:
            if len(audio) > 12_000_000:
                raise ValueError
            with wave.open(io.BytesIO(audio)) as source:
                if source.getnframes() <= 0 or not source.readframes(1):
                    raise ValueError
        except (ValueError, wave.Error, EOFError) as exc:
            raise StudioError(
                502, "offline_audio", "Windows Speech returned invalid WAV audio."
            ) from exc
        return audio, "audio/wav"
