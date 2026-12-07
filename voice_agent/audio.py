"""Bounded, local audio decoding via FFmpeg and strict document extraction."""

import array
import io
import shutil
import subprocess
import wave
import zipfile
from xml.etree import ElementTree

from .errors import StudioError


def decode(data: bytes, max_seconds: int) -> tuple[bytes, float]:
    if not (
        data.startswith((b"RIFF", b"OggS", b"fLaC", b"ID3", bytes.fromhex("1a45dfa3")))
        or data[4:8] == b"ftyp"
        or (len(data) > 2 and data[0] == 255 and data[1] & 224 == 224)
    ):
        raise StudioError(422, "invalid_audio", "Upload WAV, WebM, Ogg, FLAC, MP3 or MP4 audio.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise StudioError(503, "ffmpeg_missing", "FFmpeg is required to decode audio.")
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-format_whitelist",
                "wav,matroska,webm,ogg,flac,mp3,mov,aac",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-vn",
                "-t",
                str(max_seconds + 0.1),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=data,
            capture_output=True,
            timeout=12,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise StudioError(422, "decode_timeout", "Audio decoding exceeded its deadline.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise StudioError(422, "invalid_audio", "This audio could not be decoded.") from exc
    pcm = result.stdout
    seconds = len(pcm) / 32000
    if seconds > max_seconds:
        raise StudioError(413, "audio_duration", "Recording is longer than the configured limit.")
    samples = array.array("h")
    samples.frombytes(pcm)
    if not samples or max(abs(n) for n in samples) < 100:
        raise StudioError(422, "silence", "No audible signal was detected.")
    return pcm, seconds


def wav(pcm: bytes, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return buffer.getvalue()


def extract(data: bytes, filename: str, limit: int = 6000) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    try:
        if ext == "txt":
            value = data.decode("utf-8-sig")
            if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
                raise ValueError
        elif ext == "pdf" and data.startswith(b"%PDF-"):
            from pypdf import PdfReader, apply_configuration

            with apply_configuration(
                maximum_declared_stream_length=4_000_000,
                zlib_maximum_output_length=4_000_000,
                lzw_maximum_output_length=4_000_000,
                run_length_maximum_output_length=4_000_000,
            ):
                reader = PdfReader(io.BytesIO(data))
                if reader.is_encrypted or len(reader.pages) > 12:
                    raise ValueError
                value = "\n".join((page.extract_text() or "")[:limit] for page in reader.pages)
        elif ext == "docx" and data.startswith(b"PK"):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                index = archive.infolist()
                if len(index) > 200 or sum(item.file_size for item in index) > 8_000_000:
                    raise ValueError
                xml = archive.read("word/document.xml")
            # OOXML is UTF-8 in supported fixtures. Reject declarations even when
            # separated by UTF-16 nulls.
            sample = xml.upper().replace(b"\x00", b"")
            if b"<!DOCTYPE" in sample or b"<!ENTITY" in sample:
                raise ValueError
            value = " ".join(
                node.text or "" for node in ElementTree.fromstring(xml).iter() if node.tag.endswith("}t")
            )
        else:
            raise ValueError
    except Exception as exc:
        raise StudioError(422, "invalid_document", "Upload a readable UTF-8 TXT, PDF or DOCX.") from exc
    value = value.strip()
    if not value:
        raise StudioError(422, "empty_document", "No extractable text was found.")
    return value[:limit]
