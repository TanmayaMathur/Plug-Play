# Benchmark reproduction

Use FFmpeg, the locked Python environment, and an available CPU. Acquire the official Whisper tiny checkpoint using `plug-play models-fetch`. The public-domain English reference is the JFK utterance from the [Whisper upstream test](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/tests/test_transcribe.py). Acquire `tests/jfk.flac` from that commit and convert it to mono 16 kHz PCM16 WAV using FFmpeg. The repository does not redistribute the reference recording.

```powershell
plug-play benchmark --trials 12 --output-dir .local/mock-bench
plug-play benchmark --trials 7 --whisper-fixture .local/jfk.wav --output-dir .local/whisper-bench
python -m voice_agent.evaluation .local/jfk.wav "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
```

STT evaluation includes the clean utterance, fixed seeded noise, a faster playback variant, and silence as an expected rejection. WER and CER use punctuation-normalized copies of the same reference. One speaker and one utterance cannot estimate population accuracy. RTF divides STT latency by audio duration. CPU RSS and peak process working set (where the platform exposes it) are process-level observations, not isolated model memory. GPU memory was not measured.

Benchmark stage times use the monotonic performance clock around each call, in milliseconds. The first Whisper turn loads a cached model. Warm attempts reuse it. Nearest-rank p95 on these sample sizes is the maximum. Mock LLM and tone output are clearly identified in each raw row.

Observed result tables and first-versus-warm summaries are in [the engineering report](../FINAL_ENGINEERING_REPORT.md) and [benchmark aggregate](../benchmark.json). The retrieved public source FLAC SHA-256 was `63a4b1e4c1dc655ac70961ffbf518acbd249df237e5a0152faae9a4a836949715`.
