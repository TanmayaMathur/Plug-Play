# Installation

Python 3.11.15 and the locked CPU Torch environment were tested on Windows. The project supports Python 3.11–3.12 in package metadata. Linux setup is represented in CI but was not run here. Install FFmpeg separately and put it on PATH.

```powershell
./scripts/setup-windows.ps1
./scripts/check-environment.ps1
./scripts/start-studio.ps1 -Port 8766
```

Add `-Whisper` to the setup command for local transcription. `plug-play models-fetch` downloads the configured official tiny/base/small weight and validates it through Whisper's model loader. Set `WHISPER_CACHE` to change the project-local cache. Once acquired, transcription needs no provider keys. The standard locked Torch package is CPU. For CUDA, use a separate local environment and the [PyTorch official installation selector](https://pytorch.org/get-started/locally/) for a compatible CUDA wheel, install the Whisper extra and explicit GPU wheel there, and verify both `torch.cuda.is_available()` and a local model invocation. The CUDA code path is unverified here.

For development, `uv sync --locked --extra dev --extra legacy --extra whisper`. CLI commands include `info`, `serve`, `providers`, `demo`, `transcribe`, `chat`, `synthesize`, `process`, `models-fetch`, and `benchmark`. The optional legacy extra supplies Flask for `python app.py`; close Studio or choose a separate process port before running that compatibility module.
