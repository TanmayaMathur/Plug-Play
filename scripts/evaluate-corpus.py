"""Evaluate deterministic FLEURS subsets without tracking third-party audio."""

import argparse
import array
import json
import random
import statistics
import time
from pathlib import Path

from voice_agent import Options, Settings, Studio
from voice_agent.audio import decode, wav
from voice_agent.errors import StudioError
from voice_agent.evaluation import csv_rows, edit_distance, mix_noise, normalize


def load_cases(directory, count):
    import pyarrow.parquet as pq

    for lang, config in (("en", "en_us"), ("hi", "hi_in")):
        index = set()
        corpus = pq.ParquetFile(directory / (config + ".parquet"))
        for batch in corpus.iter_batches(batch_size=16, columns=["id", "audio", "transcription"]):
            for record in batch.to_pylist():
                reference = normalize(record["transcription"])
                if not reference or reference in index:
                    continue
                try:
                    pcm, duration = decode(record["audio"]["bytes"], max_seconds=28)
                except StudioError:
                    continue
                if duration < 1:
                    continue
                index.add(reference)
                yield lang, str(record["id"]), reference, pcm, duration, len(index)
                if len(index) == count:
                    break
            if len(index) == count:
                break


def row_for(studio, lang, name, reference, payload, variant, size, *, duration=None, snr_db=None):
    expected = reference.split()
    error = None
    start = time.perf_counter()
    try:
        result = studio.transcribe(payload, Options(stt="whisper", language=lang))
    except StudioError as exc:
        result = {}
        error = exc.code
    actual = normalize(result.get("transcript", ""))
    stt_ms = result.get("timings_ms", {}).get("stt")
    sec = result.get("audio_seconds", duration)
    word_errors = edit_distance(expected, actual.split()) if reference else ""
    char_errors = edit_distance(reference, actual) if reference else ""
    return {
        "dataset": "Google FLEURS" if reference else "synthetic",
        "license": "CC-BY-4.0" if reference else "",
        "model": studio.settings.whisper_model,
        "device": studio.settings.whisper_device,
        "precision": studio.settings.whisper_precision,
        "wer": word_errors / len(expected) if expected else "",
        "cer": char_errors / len(reference) if reference else "",
        "language": lang,
        "id": name,
        "variant": variant,
        "length_group": size,
        "snr_db": round(snr_db, 3) if snr_db is not None else None,
        "reference": reference,
        "prediction": actual,
        "error": error,
        "status": "PASS"
        if error == {"silence": "silence", "invalid": "invalid_audio"}.get(variant)
        else "FAIL",
        "word_errors": word_errors,
        "reference_words": len(expected),
        "char_errors": char_errors,
        "reference_chars": len(reference),
        "audio_seconds": sec,
        "stt_ms": stt_ms,
        "total_ms": round(1000 * (time.perf_counter() - start), 3),
        "rtf": stt_ms / (1000 * sec) if stt_ms and sec else "",
    }


def summary(rows):
    groups = {}
    for lang in ("en", "hi"):
        for variant in ("clean", "noise", "noise_10db", "faster", "silence", "invalid"):
            cases = [r for r in rows if r["language"] == lang and r["variant"] == variant]
            if not cases:
                continue
            words = sum(r["reference_words"] for r in cases)
            chars = sum(r["reference_chars"] for r in cases)
            latencies = [r["stt_ms"] for r in cases if r["stt_ms"] is not None]
            groups[f"{lang}/{variant}"] = {
                "n": len(cases),
                "failures": sum(r["status"] == "FAIL" for r in cases),
                "wer": sum(r["word_errors"] for r in cases) / words if words else None,
                "cer": sum(r["char_errors"] for r in cases) / chars if chars else None,
                "median_stt_ms": statistics.median(latencies) if latencies else None,
            }
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, choices=range(1, 51), default=25)
    parser.add_argument("--language", choices=["en", "hi"])
    parser.add_argument("--output", type=Path, default=Path("V21_CORPUS_RESULTS.csv"))
    args = parser.parse_args()
    rng = random.Random(21)
    rows = []
    with Studio(Settings.from_env()) as studio:
        for lang, name, reference, pcm, duration, i in load_cases(args.directory, args.count):
            samples = array.array("h")
            if i <= 5:
                samples.frombytes(pcm)
                noise = array.array("h", (rng.randint(-1800, 1800) for _ in samples))
            if args.language and args.language != lang:
                continue
            size = "short" if duration < 8 else "long"
            rows.append(
                row_for(studio, lang, name, reference, wav(pcm), "clean", size, duration=duration)
            )
            if i <= 5:
                for variant, target in (("noise", None), ("noise_10db", 10)):
                    mixed, snr = mix_noise(samples, noise, target_snr_db=target)
                    rows.append(
                        row_for(
                            studio,
                            lang,
                            name,
                            reference,
                            wav(mixed.tobytes()),
                            variant,
                            size,
                            duration=duration,
                            snr_db=snr,
                        )
                    )
                rows.append(
                    row_for(
                        studio,
                        lang,
                        name,
                        reference,
                        wav(pcm, 19200),
                        "faster",
                        size,
                        duration=duration / 1.2,
                    )
                )
        for lang in ("en", "hi"):
            if args.language and args.language != lang:
                continue
            rows.append(row_for(studio, lang, "synthetic", "", wav(bytes(32000)), "silence", "short"))
            rows.append(row_for(studio, lang, "synthetic", "", b"invalid audio", "invalid", "short"))
    csv_rows(args.output, rows)
    aggregate = summary(rows)
    args.output.with_suffix(".json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
