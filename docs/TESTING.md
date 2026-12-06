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

For Chromium smoke, start Studio on port 18766 and run the offline demo to generate `.local/demo.wav`. Install Playwright in an isolated local tool environment, set `PLAYWRIGHT_MODULE` to its module path if needed, and set `CHROME_BIN` for a local Chrome executable or install Playwright Chromium. Run `node scripts/browser-smoke.cjs`. The script uses a controlled fake microphone stream, does not collect personal conversations, and writes screenshots under docs/. Live vendors and native phone browsers remain unverified. V2.1 CUDA checks are separate, opt-in runtime checks.

## V2.1 results

Local suites passed 41 pytest tests and 12 Chromium checks, with 87% overall and 95% core coverage. Tests cover actual Windows speech, Unicode, invalid or missing voices, operating system timeout and concurrent synthesis, plus browser playback from the real CPU Whisper to Windows Speech path. The browser suite uses a simulated media device for recording and verifies real transcription and WAV playback on the upload path. The supplemental ledger records CUDA, credential, hosting and CI outcomes. Corpus recognition errors are measured separately. [Test results](../TEST_RESULTS.csv) · [Benchmark reproduction](BENCHMARK_RESULTS.md)

## Defect-closure regression

All 44 pytest tests and 12 Chromium checks passed locally. Overall coverage remained 87%, with 95% core coverage. Added tests for calibrated-noise generation and exact compatibility with the legacy noise vector, Hindi-only Small beam selection, and Azure key-format detection using a synthetic pattern. Corpus suppression and recognition errors remain separate from test-suite failures.
