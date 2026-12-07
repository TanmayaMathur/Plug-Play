"""Deterministic benchmark fixtures and editable STT corpus evaluation."""

import argparse
import array
import csv
import itertools
import json
import math
import random
import statistics
import time
import unicodedata
import wave
from pathlib import Path

import psutil

from .audio import wav
from .cli import demo_audio
from .config import Settings
from .core import Options, Studio
from .errors import StudioError


def edit_distance(a, b):
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, last[j] + 1, last[j - 1] + (x != y)))
        last = current
    return last[-1]


def normalize(text):
    return " ".join(
        "".join(
            c if not unicodedata.category(c).startswith("P") else " "
            for c in unicodedata.normalize("NFC", text).casefold()
        ).split()
    )


def mix_noise(samples, noise, *, target_snr_db=None):
    """Mix aligned PCM16 samples and report the measured post-clipping SNR."""
    signal_power = sum(value * value for value in samples)
    noise_power = sum(value * value for value in noise)
    scale = 1.0
    if target_snr_db is not None and signal_power and noise_power:
        scale = math.sqrt(signal_power / noise_power) * 10 ** (-target_snr_db / 20)
    mixed = array.array(
        "h", (max(-32768, min(32767, x + round(scale * y))) for x, y in zip(samples, noise, strict=True))
    )
    added_power = sum((x - y) ** 2 for x, y in zip(samples, mixed, strict=True))
    snr_db = 10 * math.log10(signal_power / added_power) if signal_power and added_power else None
    return mixed, snr_db


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(itertools.chain.from_iterable(row.keys() for row in rows))),
        )
        writer.writeheader()
        writer.writerows(rows)


def benchmark(settings, path: Path, trials: int, fixture: Path | None = None, tts="tone"):
    if not 1 <= trials <= 100:
        raise ValueError("Use 1–100 trials.")
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    mode = ("whisper" if fixture else "mock-stt") + "/mock-llm/" + tts
    options = Options(stt="whisper", language="en", tts=tts) if fixture else Options(tts=tts)
    source = fixture.read_bytes() if fixture else demo_audio()
    with Studio(settings) as studio:
        for trial in range(trials):
            before = psutil.Process().memory_info().rss
            try:
                result = studio.process(studio.sessions.create(), options, audio=source)
                rows.append(
                    {
                        "trial": trial + 1,
                        "mode": mode,
                        "phase": "first" if not trial else "warm",
                        "status": "PASS",
                        "rss_before_bytes": before,
                        "rss_after_bytes": psutil.Process().memory_info().rss,
                        **result["timings_ms"],
                    }
                )
            except StudioError as exc:
                rows.append(
                    {
                        "trial": trial + 1,
                        "mode": mode,
                        "phase": "first" if not trial else "warm",
                        "status": "FAIL",
                        "error": exc.code,
                    }
                )
    csv_rows(path / "BENCHMARK_RESULTS.csv", rows)
    result = {
        "mode": mode,
        "n": len(rows),
        "success": sum(r["status"] == "PASS" for r in rows),
        "stages_ms": {},
    }
    for stage in ("preprocess", "stt", "llm", "tts", "total"):
        x = sorted(r[stage] for r in rows if stage in r)
        if x:
            result["stages_ms"][stage] = {
                "mean": statistics.mean(x),
                "median": statistics.median(x),
                "p95": x[math.ceil(0.95 * len(x)) - 1],
                "maximum": x[-1],
            }
    (path / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def speech_eval(fixture: Path, reference: str, output: Path):
    with wave.open(str(fixture), "rb") as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, 16000):
            raise ValueError("The evaluation fixture must be mono 16 kHz PCM16.")
        original = array.array("h")
        original.frombytes(reader.readframes(reader.getnframes()))
    rng = random.Random(23)
    noisy = array.array("h", (min(32767, max(-32768, n + rng.randint(-1600, 1600))) for n in original))
    # Speed variant changes playback rate, including pitch. It is one derivative
    # of the same speaker/utterance, not another independent corpus item.
    variants = [
        ("clean", wav(original.tobytes()), reference),
        ("noise_seed23", wav(noisy.tobytes()), reference),
        ("faster_1_2x", wav(original.tobytes(), 19200), reference),
        ("silence", wav(bytes(16000)), ""),
    ]
    rows = []
    settings = Settings.from_env()
    with Studio(settings) as studio:
        for name, source, expected in variants:
            phase = "first" if not rows else "warm"
            start = time.perf_counter()
            row = {
                "case": name,
                "model": settings.whisper_model,
                "device": settings.whisper_device,
                "phase": phase,
                "reference": expected,
            }
            try:
                response = studio.transcribe(source, Options(stt="whisper", language="en"))
                a, b = [normalize(t) for t in (expected, response["transcript"])]
                stt_ms = response["timings_ms"]["stt"]
                row.update(
                    status="PASS" if expected else "FAIL",
                    transcript=response["transcript"],
                    wer=edit_distance(a.split(), b.split()) / max(1, len(a.split())),
                    cer=edit_distance(a, b) / max(1, len(a)),
                    stt_ms=stt_ms,
                    rtf=stt_ms / (1000 * response["audio_seconds"]),
                )
            except StudioError as exc:
                row.update(
                    status="PASS" if name == "silence" and exc.code == "silence" else "FAIL",
                    outcome=exc.code,
                )
            mem = psutil.Process().memory_info()
            row.update(
                total_ms=(time.perf_counter() - start) * 1000,
                rss_bytes=mem.rss,
                peak_process_rss_bytes=getattr(mem, "peak_wset", None),
            )
            rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    csv_rows(output / "SPEECH_EVALUATION_RESULTS.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("reference")
    parser.add_argument("--output", type=Path, default=Path(".local/results"))
    args = parser.parse_args()
    print(
        json.dumps(speech_eval(args.fixture, args.reference, args.output), ensure_ascii=False, indent=2)
    )
