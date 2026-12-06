# Plug-Play Studio

Local voice-agent workbench. Record or upload audio, transcribe with Whisper, select a language model, and play back a response. The shared Python SDK runs under the CLI and the FastAPI service.

The August 2025 Tequity Hackathon prototype was a team project. Runner-up and Team Leader are user-supplied achievements. The original team reference is [Rajpatel800/tequity](https://github.com/Rajpatel800/tequity). This branch keeps the original Git history. The December 2026 changes introduce the Studio interface, shared providers, session isolation, tested REST endpoints, and repeatable evaluation.

![Local Studio screenshot showing a mock conversation](docs/studio-screenshot.png)

## Run locally

Install Git, uv, and FFmpeg. Run from the repository root on Windows.

```powershell
uv sync --locked --python 3.11
uv run --no-sync plug-play demo --out .local-demo.wav
uv run --no-sync plug-play serve --port 8766
```

Open http://127.0.0.1:8766. The default demo uses deterministic mock STT, mock LLM, and an audible tone instead of synthesized speech. Studio labels each selected provider. The UI supports microphone recording, uploads, document previews, text chat, playback and session reset.

For real local transcription:

```powershell
uv sync --locked --python 3.11 --extra whisper
uv run --no-sync plug-play models-fetch
uv run --no-sync plug-play transcribe input.wav --language en
uv run --no-sync plug-play process input.wav --out demo-tone.wav
```

## Architecture and scope

Browser / REST / CLI → shared Studio → FFmpeg → STT → LLM → TTS. Document context and conversation history are bounded per session. Whisper runs locally; OpenRouter and the administrator-configured OpenAI-compatible endpoint are optional LLM paths. Azure Speech provides cloud WAV or MP3 synthesis. The original Flask filename is a thin, localhost-only compatibility module with status endpoints. V2 application functionality uses FastAPI REST. Streaming is outside this release.

- [Setup and model acquisition](docs/INSTALLATION.md)
- [Architecture and SDK](docs/ARCHITECTURE.md)
- [Provider configuration](docs/PROVIDER_GUIDE.md)
- [API reference](docs/API_REFERENCE.md)
- [Security and privacy](docs/SECURITY_AND_PRIVACY.md)
- [Testing](docs/TESTING.md) and [benchmarks](docs/BENCHMARK_RESULTS.md)
- [Original vs modernized](docs/ORIGINAL_VS_MODERNIZED.md) and [resume claims](docs/RESUME_CLAIM_VERIFICATION.md)

## Publication status

The historic public snapshot contains credential-shaped material, including compiled copies. Owners should rotate and revoke those credentials and assess public clones/forks. This branch removes the material from current source while preserving history. The original MIT statement has been withdrawn pending contributor permissions. No new license has been assigned. Keep the V2 work local pending owner approval and rights review.
