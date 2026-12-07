"""Command line interface over the same SDK used by Studio."""

import argparse
import array
import base64
import json
import shutil
import sys
from pathlib import Path

from .audio import wav
from .config import Settings
from .core import Options, Studio
from .errors import StudioError


def demo_audio():
    return wav(array.array("h", [1400, 800, -1400, -800] * 3000).tobytes())


def save_turn(result, output):
    payload = result.pop("audio_b64", None)
    if payload:
        Path(output).write_bytes(base64.b64decode(payload))
        result["audio_file"] = output
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="plug-play")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in (
        "info",
        "providers",
        "demo",
        "benchmark",
        "models-fetch",
        "serve",
        "transcribe",
        "chat",
        "synthesize",
        "process",
    ):
        cmd = sub.add_parser(name)
        if name in ("transcribe", "process"):
            cmd.add_argument("audio", type=Path)
        if name in ("chat", "synthesize"):
            cmd.add_argument("text")
        if name in ("demo", "process", "synthesize"):
            cmd.add_argument("--out", default="response.wav")
        if name in ("transcribe", "process", "demo"):
            cmd.add_argument("--stt", choices=["whisper", "mock"], default="whisper")
            cmd.add_argument("--language", choices=["en", "hi", "auto"], default="auto")
        if name in ("chat", "process"):
            cmd.add_argument("--llm", choices=["mock", "openrouter", "custom"], default="mock")
            cmd.add_argument("--model")
        if name == "demo":
            cmd.add_argument("--audio", type=Path, help="Existing audio fixture for real Whisper")
        if name in ("synthesize", "process", "demo"):
            cmd.add_argument("--tts", choices=["tone", "azure", "offline"], default="offline")
            cmd.add_argument("--voice", default="auto")
            cmd.add_argument("--format", dest="output", choices=["wav", "mp3"], default="wav")
        if name == "serve":
            cmd.add_argument("--port", type=int, default=8766)
        if name == "benchmark":
            cmd.add_argument("--trials", type=int, default=8)
            cmd.add_argument("--whisper-fixture", type=Path)
            cmd.add_argument("--tts", choices=["tone", "offline"], default="tone")
            cmd.add_argument("--output-dir", type=Path, default=Path(".local/results"))

    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.cmd == "serve":
            import uvicorn

            from .web import create_app

            uvicorn.run(
                create_app(settings),
                host="127.0.0.1",
                port=args.port,
                access_log=False,
                limit_concurrency=settings.max_workers * 4,
                timeout_keep_alive=5,
            )
            return 0
        if args.cmd == "models-fetch":
            import whisper

            whisper.load_model(
                settings.whisper_model, device="cpu", download_root=settings.whisper_cache
            )
            print("Verified the official Whisper model in the configured cache.")
            return 0
        if args.cmd == "benchmark":
            from .evaluation import benchmark

            print(
                json.dumps(
                    benchmark(settings, args.output_dir, args.trials, args.whisper_fixture, args.tts),
                    indent=2,
                )
            )
            return 0

        with Studio(settings) as studio:
            if args.cmd in ("info", "providers"):
                data = studio.providers.capabilities()
                if args.cmd == "info":
                    data.update(
                        python=sys.version.split()[0],
                        ffmpeg=bool(shutil.which("ffmpeg")),
                        whisper_device=settings.whisper_device,
                    )
                print(json.dumps(data, indent=2))
                return 0
            options = Options(
                **{key: val for key, val in vars(args).items() if key in Options.model_fields}
            )
            if args.cmd in ("process", "transcribe"):
                with args.audio.open("rb") as f:
                    audio = f.read(settings.max_upload_bytes + 1)
                if args.cmd == "transcribe":
                    print(json.dumps(studio.transcribe(audio, options), ensure_ascii=False))
                else:
                    save_turn(studio.process(studio.sessions.create(), options, audio=audio), args.out)
            elif args.cmd == "synthesize":
                if not 1 <= len(args.text.strip()) <= 1500:
                    raise ValueError("Text must be 1–1500 characters.")
                save_turn(studio.synthesize(args.text, options), args.out)
            elif args.cmd == "demo":
                if args.audio:
                    with args.audio.open("rb") as source:
                        audio = source.read(settings.max_upload_bytes + 1)
                elif options.stt == "mock":
                    audio = demo_audio()
                else:
                    raise StudioError(
                        422, "fixture_required", "Provide --audio or explicitly choose --stt mock."
                    )
                save_turn(studio.process(studio.sessions.create(), options, audio=audio), args.out)
            elif args.cmd == "chat":
                print(
                    studio.process(studio.sessions.create(), options, text=args.text, speak=False)[
                        "response"
                    ]
                )
    except StudioError as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1
    except (ImportError, OSError, ValueError):
        print(
            "Could not complete the command. Check dependencies, paths and configuration.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
