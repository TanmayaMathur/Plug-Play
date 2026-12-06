# Testing

```powershell
uv sync --locked --extra dev --extra legacy --extra whisper
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy --follow-imports=silent voice_agent/errors.py voice_agent/config.py
uv run --no-sync pytest --cov=voice_agent --cov-report=term-missing --junitxml=.local/pytest.xml
uv run --no-sync python scripts/scan_secrets.py
uv pip check
uv build
```

FFmpeg is needed for audio route tests. The model-availability regression skips if Whisper/Torch is absent. Cloud provider tests use controlled mocks. The custom loopback fixture exercises real HTTP without external requests. Tests check failure status, media safety, document parsing, request bounds, context boundaries and session lifetime. The prompt test verifies isolation of structural instructions from serialized document content; it does not measure malicious-instruction compliance in a live model.

For Chromium smoke, start Studio on port 18766 and run the offline demo to generate `.local/demo.wav`. Install Playwright in an isolated local tool environment, set `PLAYWRIGHT_MODULE` to its module path if needed, and set `CHROME_BIN` for a local Chrome executable or install Playwright Chromium. Run `node scripts/browser-smoke.cjs`. The script uses a controlled fake microphone stream, does not collect personal conversations, and writes screenshots under docs/. Live vendor, native phone browser and CUDA checks remain unverified.
