# Plug-Play Studio V2.1

A local voice-agent workbench with real Whisper transcription, configurable LLM providers and optional Windows speech synthesis. Studio, the CLI and the installable Python SDK share a bounded FastAPI-backed pipeline.

**Project history** — August 2025 Tequity Hackathon team prototype. Runner-up and Team Leader are user-supplied achievements. The original collaboration is credited to [Rajpatel800/tequity](https://github.com/Rajpatel800/tequity). V2 and V2.1 are December 2026 AI-assisted modernization. [GitHub repository](https://github.com/TanmayaMathur/Plug-Play) · [Original prototype on Vercel](https://geek-godzzz.vercel.app/). V2.1 is local; the legacy Vercel deployment is not a verified working demo.

![Verified local Studio with Whisper and Windows speech](docs/studio-screenshot.png)

## Run the local demo

Install Git, uv, and FFmpeg. From the repository root on Windows:

```powershell
uv sync --locked --python 3.11 --extra whisper
uv run --no-sync plug-play models-fetch
uv run --no-sync plug-play serve --port 8766
```

Open [Studio](http://127.0.0.1:8766). Select **Whisper** and **offline** with an installed English voice. Keep **mock** as the LLM. Record or upload a short clip and choose **Process audio**. Studio plays actual local spoken WAV output and labels the LLM as simulated. After model acquisition this path needs no cloud credentials. The deterministic tone remains an explicit test option.

```powershell
uv run --no-sync plug-play providers
uv run --no-sync plug-play demo --audio .local/jfk.wav --language en --out .local/spoken.wav
```

Windows English David and Zira were verified. On the same 25 Hindi FLEURS clips, optional CUDA Small with three-beam Hindi decoding improved WER from 146.9% to 58.8% and CER from 120.0% to 29.1%. Hindi errors remain substantial. The default English path still uses Tiny. Hindi synthesis needs an installed compatible Hindi Windows voice; none was detected here. Reset history and uploaded context using the session controls. Cancel stops a turn at the next stage boundary.

## Architecture

Browser, REST and CLI → shared Studio SDK → FFmpeg → STT → LLM → TTS. Documents and conversation history stay bounded within a session. V2.1 adds Windows Speech output, progress and cancellation to the V2 architecture. [Original versus modernized](docs/ORIGINAL_VS_MODERNIZED.md). The original Flask filename retains a small local compatibility module.

| Stage | Choices |
|---|---|
| STT | Local Whisper CPU/CUDA, deterministic test STT |
| LLM | Mock, OpenRouter, explicitly approved OpenAI-compatible endpoint |
| TTS | Windows Speech WAV, Azure Speech adapter, simulated tone |

The regular lock installs CPU Torch. The RTX 4050 overlay ran Whisper Tiny, Base and Small. On the same 11-second English clip, Tiny FP32 median STT was 922 ms on CPU and 337 ms on CUDA over 12 warm runs each. OpenRouter and Azure are fixture-verified only. [Architecture and SDK](docs/ARCHITECTURE.md) · [Install and device setup](docs/INSTALLATION.md) · [Provider configuration](docs/PROVIDER_GUIDE.md) · [REST API](docs/API_REFERENCE.md)

## Evidence and release status

**44 pytest cases and 12 Chromium checks passed locally.** Coverage measured 87% overall and 95% for the core pipeline. Real browser audio passed with local Whisper and Windows Speech. The locked install and fresh wheel passed. See [testing](docs/TESTING.md) and the [benchmark report](docs/BENCHMARK_RESULTS.md) for CPU/GPU timings and the 25-English / 25-Hindi evaluation.

The current scan found no credential-pattern matches. Historical OpenRouter and Azure Speech keys remain in Git history. Owners must confirm OpenRouter revocation and Azure key regeneration. Original redistribution authorization, including any proposed license, is pending. V2.1 is suitable for a scoped local demo. Public release and deployment are on hold. [Security and credential checklist](docs/SECURITY_AND_PRIVACY.md) · [Release preparation](docs/RELEASE_V21.md) · [Final engineering report](FINAL_ENGINEERING_REPORT.md)

## Two-to-three-minute recruiter walkthrough

Prepare the model and start Studio ahead of time. Capture your own short English sample or prepare the project's public JFK fixture once.

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac' -OutFile .local/jfk.flac
ffmpeg -y -i .local/jfk.flac -ac 1 -ar 16000 -c:a pcm_s16le .local/jfk.wav
```

1. Use English, Whisper, mock LLM and Windows offline speech. Upload the fixture, wait for the transcript, and play the spoken reply.
2. Walk through the on-screen stage timings and session reset. Point out which stage uses simulated text.
3. Show the CPU/CUDA table and English/Hindi error results. Explain the small sample sizes and the limits of this machine's Hindi speech capability. [Interview notes](docs/TECHNICAL_INTERVIEW_GUIDE.md)
