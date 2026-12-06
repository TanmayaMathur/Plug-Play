"""Compare small Whisper runs. Defer CUDA when the logged preflight looks busy."""

import argparse
import gc
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from voice_agent import Options, Settings, Studio
from voice_agent.errors import StudioError
from voice_agent.evaluation import csv_rows


def gpu_available():
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        )
        utilization, free = map(int, rows.splitlines()[0].split(","))
        processes = subprocess.check_output(["nvidia-smi"], timeout=5, text=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    # Do not interfere with another Python/Whisper inference task.
    has_inference = any(
        "python" in row.lower() or "whisper" in row.lower()
        for row in processes.splitlines()
        if "|" in row and str(os.getpid()) not in re.findall(r"\b\d+\b", row)
    )
    return utilization < 15 and free >= 2500 and not has_inference


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("V21_DEVICE_RESULTS.csv"))
    parser.add_argument(
        "--case", choices=["cpu", "auto", "cuda-fp32", "cuda-fp16", "cuda-base", "cuda-small"]
    )
    parser.add_argument("--warm-runs", type=int, choices=range(1, 101), default=10, metavar="N")
    parser.add_argument("--voice-chain", type=Path)
    args = parser.parse_args()
    data = args.audio.read_bytes()
    rows = []
    cases = [("cpu", "tiny", "fp32"), ("auto", "tiny", "auto")]
    if torch.cuda.is_available():
        cases = [
            ("cpu", "tiny", "fp32"),
            ("cuda", "tiny", "fp32"),
            ("cuda", "tiny", "fp16"),
            ("cuda", "base", "fp16"),
        ]
    selections = {
        "cpu": ("cpu", "tiny", "fp32"),
        "auto": ("auto", "tiny", "auto"),
        "cuda-fp32": ("cuda", "tiny", "fp32"),
        "cuda-fp16": ("cuda", "tiny", "fp16"),
        "cuda-base": ("cuda", "base", "fp16"),
        "cuda-small": ("cuda", "small", "fp16"),
    }
    if args.case:
        cases = [selections[args.case]]
    for device, model, precision in cases:
        if device == "cuda" and not gpu_available():
            rows.append(
                {
                    "requested": device,
                    "model": model,
                    "precision": precision,
                    "status": "BLOCKED",
                    "reason": "GPU preflight showed other activity or low free memory",
                }
            )
            continue
        cfg = Settings(whisper_model=model, whisper_device=device, whisper_precision=precision)
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with Studio(cfg) as studio:
                if "whisper" not in studio.providers.stt:
                    raise StudioError(503, "model_missing", "Acquire the requested model.")
                outputs = []
                for _ in range(1 + args.warm_runs):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = studio.transcribe(data, Options(stt="whisper", language="en"))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    result["synchronized_total_ms"] = 1000 * (time.perf_counter() - start)
                    outputs.append(result)
                adapter = studio.providers.stt["whisper"]
                actual = str(adapter._model.device)
                for i, item in enumerate(outputs, 1):
                    rows.append(
                        {
                            "requested": device,
                            "actual_device": actual,
                            "model": model,
                            "precision": precision,
                            "trial": i,
                            "phase": "cold" if i == 1 else "warm",
                            "stt_ms": item["timings_ms"]["stt"],
                            "model_init_ms": adapter.model_init_ms if i == 1 else "",
                            "synchronized_total_ms": round(item["synchronized_total_ms"], 3),
                            "rtf": round(item["timings_ms"]["stt"] / (1000 * item["audio_seconds"]), 4),
                            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved()
                            if device == "cuda"
                            else "",
                            "audio_seconds": item["audio_seconds"],
                            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()
                            if device == "cuda"
                            else "",
                            "torch": torch.__version__,
                            "transcript": item["transcript"],
                            "status": "PASS",
                        }
                    )
                if args.voice_chain:
                    turn = studio.process(
                        studio.sessions.create(),
                        Options(stt="whisper", language="en", tts="offline"),
                        audio=data,
                    )
                    import base64
                    import io
                    import wave

                    with wave.open(io.BytesIO(base64.b64decode(turn["audio_b64"]))) as speech:
                        seconds = speech.getnframes() / speech.getframerate()
                        if seconds <= 0:
                            raise ValueError("Offline output is empty.")
                    args.voice_chain.write_text(
                        json.dumps(
                            {
                                "device": actual,
                                "spoken_seconds": seconds,
                                "providers": turn["providers"],
                                "timings_ms": turn["timings_ms"],
                                "status": "PASS",
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
            del studio
        except StudioError as exc:
            rows.append(
                {
                    "requested": device,
                    "model": model,
                    "precision": precision,
                    "status": "BLOCKED",
                    "reason": exc.code,
                }
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    csv_rows(args.output, rows)
    warm = {}
    for row in rows:
        if row.get("phase") == "warm":
            key = f"{row['requested']}/{row['model']}/{row['precision']}"
            warm.setdefault(key, []).append(row["stt_ms"])
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "rows": len(rows),
                "warm_stt_ms": {
                    key: {
                        "n": len(values),
                        "median": statistics.median(values),
                        "p95_nearest_rank": sorted(values)[math.ceil(0.95 * len(values)) - 1],
                        "min": min(values),
                        "max": max(values),
                    }
                    for key, values in warm.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
