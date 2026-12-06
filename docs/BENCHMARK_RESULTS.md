# Benchmark reproduction

Use FFmpeg, the locked Python environment, and an available CPU. Acquire the official Whisper tiny checkpoint using `plug-play models-fetch`. The public-domain English reference is the JFK utterance from the [Whisper upstream test](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/tests/test_transcribe.py). Acquire `tests/jfk.flac` from that commit and convert it to mono 16 kHz PCM16 WAV using FFmpeg. The repository does not redistribute the reference recording.

```powershell
plug-play benchmark --trials 12 --output-dir .local/mock-bench
plug-play benchmark --trials 7 --whisper-fixture .local/jfk.wav --output-dir .local/whisper-bench
python -m voice_agent.evaluation .local/jfk.wav "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
```

STT evaluation includes the clean utterance, fixed seeded noise, a faster playback variant, and silence as an expected rejection. WER and CER use punctuation-normalized copies of the same reference. One speaker and one utterance cannot estimate population accuracy. RTF divides STT latency by audio duration. CPU RSS and peak process working set (where the platform exposes it) are process-level observations, not isolated model memory. This V2 baseline did not measure GPU memory. V2.1 measurements follow.

Benchmark stage times use the monotonic performance clock around each call, in milliseconds. The first Whisper turn loads a cached model. Warm attempts reuse it. Nearest-rank p95 on these sample sizes is the maximum. Mock LLM and tone output are clearly identified in each raw row.

Observed result tables and first-versus-warm summaries are in [the engineering report](../FINAL_ENGINEERING_REPORT.md) and [benchmark aggregate](../benchmark.json). The retrieved public source FLAC SHA-256 was `63a4b1e4c1dc655ac70961ffbf518acbd249df237e5a0152faae9a4a836949715`.

## V2.1 reproduction

For each cold comparison, launch the script in a fresh process. The first Whisper call uses a downloaded checkpoint, then two warm calls reuse it. The script synchronizes CUDA and reports peak allocated and reserved GPU memory. Use the same 11-second JFK WAV on CPU and GPU, copying outputs to new paths when benchmarking a specific case. It defers CUDA if the preflight detects competing activity.

```powershell
.\.venv\Scripts\python.exe scripts/compare-devices.py .local/jfk.wav --case auto --output .local/cpu-auto.csv
$env:PYTHONPATH = (Resolve-Path .local/cuda-overlay).Path
.\.venv\Scripts\python.exe scripts/compare-devices.py .local/jfk.wav --output .local/device-comparison.csv
Remove-Item Env:PYTHONPATH
```

FLEURS test shards `en_us` and `hi_in` are licensed CC BY 4.0. Only these two test shards were downloaded. Save them under `.local/fleurs/` as `en_us.parquet` and `hi_in.parquet`. Verify SHA-256 before using the evaluator. [Dataset card and attribution](https://huggingface.co/datasets/google/fleurs/blob/main/README.md) · [English test shard](https://huggingface.co/api/datasets/google/fleurs/parquet/en_us/test/0.parquet) · [Hindi test shard](https://huggingface.co/api/datasets/google/fleurs/parquet/hi_in/test/0.parquet)

| Shard | SHA-256 |
|---|---|
| English | `6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d` |
| Hindi | `8a0be26c5584c1478233a6f47fb90275c713f72565327ea1da76c9f1cd5dd38b` |

```powershell
uv pip install --python .venv/Scripts/python.exe --target .local/corpus-deps 'pyarrow==26.0.1'
$env:PYTHONPATH = (Resolve-Path .local/corpus-deps).Path
.\.venv\Scripts\python.exe scripts/evaluate-corpus.py .local/fleurs --count 25 --output .local/corpus-evaluation.csv
Remove-Item Env:PYTHONPATH
```

The sample contains 25 distinct normalized clean references per language, five noisy derivatives and five faster derivatives per language, two silence cases and two invalid cases. Normalization uses NFC, Unicode case folding, punctuation-to-space and whitespace collapse while retaining Devanagari combining marks. Corpus WER/CER divides total edit operations by total reference units for each language and condition. Missing transcripts count as deletions; invalid and silent negative probes are reported separately. Derived normalized transcripts and metrics in the raw CSV are attributed to Google FLEURS, with transformed clips and predictions generated locally. [Raw speech measurements](../SPEECH_EVALUATION_RESULTS.csv) · [Raw timing measurements](../BENCHMARK_RESULTS.csv) · [Aggregate results](../benchmark.json)
