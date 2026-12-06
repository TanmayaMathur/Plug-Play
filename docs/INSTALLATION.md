# Installation

Python 3.11.15 and the locked CPU Torch environment were tested on Windows. The project supports Python 3.11–3.12 in package metadata. Linux setup is represented in CI but was not run here. Install FFmpeg separately and put it on PATH.

```powershell
./scripts/setup-windows.ps1
./scripts/check-environment.ps1
./scripts/start-studio.ps1 -Port 8766
```

Add `-Whisper` to the setup command for local transcription. `plug-play models-fetch` downloads the configured official tiny/base/small weight and validates it through Whisper's model loader. Set `WHISPER_CACHE` to change the project-local cache. Once acquired, transcription needs no provider keys. The standard locked Torch package is CPU. For CUDA, use a separate local environment and the [PyTorch official installation selector](https://pytorch.org/get-started/locally/) for a compatible CUDA wheel, install the Whisper extra and explicit GPU wheel there, and verify both `torch.cuda.is_available()` and a local model invocation. The separate CUDA configuration below was verified on the RTX 4050.

For development, `uv sync --locked --extra dev --extra legacy --extra whisper`. CLI commands include `info`, `serve`, `providers`, `demo`, `transcribe`, `chat`, `synthesize`, `process`, `models-fetch`, and `benchmark`. The optional legacy extra supplies Flask for `python app.py`; close Studio or choose a separate process port before running that compatibility module.

## V2.1 Windows voice and CUDA

List detected options with `uv run --no-sync plug-play providers`. Set `OFFLINE_SPEECH_RATE` to an integer between -10 and 10 (default 0). The verified EN voices are Microsoft David Desktop and Microsoft Zira Desktop. With OS-owner approval, look for Hindi under Windows Settings → Time & language → Speech → Manage voices → Add voices, then restart Studio and check that System.Speech actually lists a Hindi voice. Some Windows voices are exposed only via newer Windows speech APIs. This application requires a voice that appears in System.Speech and reports Hindi unavailable when none can be used.

Keep the default locked CPU environment. The verified local overlay used Python 3.11, Torch 2.14.1+cu130 and NVIDIA driver 621.01. Check available resources using `nvidia-smi` before any GPU run. Use the official PyTorch index and a compatible driver.

```powershell
uv pip install --python .venv/Scripts/python.exe --target .local/cuda-overlay --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple 'torch==2.14.1+cu130'
$env:PYTHONPATH = (Resolve-Path .local/cuda-overlay).Path
$env:WHISPER_DEVICE = 'cuda'
$env:WHISPER_PRECISION = 'fp16'
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
.\.venv\Scripts\plug-play.exe serve --port 8766
```

Unset the three overrides before returning to the locked CPU configuration. Set the Whisper device to `auto` for automatic selection and CPU fallback when CUDA is unavailable.

## Hindi recognition profile

The default model remains multilingual `tiny`. The scoped Hindi evaluation used multilingual `small` on CUDA with FP16. For a Hindi demo, use a separate shell and set `$env:WHISPER_MODEL = 'small'` before running `plug-play models-fetch` and starting Studio with the CUDA overlay. Select Hindi explicitly in Studio. Small then uses three-beam transcription for Hindi. English and automatic language selection retain their existing decoding policy. The checkpoint uses roughly 461 MiB of local disk space. Hindi offline synthesis has its own voice requirement.
