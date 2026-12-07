# Plug-Play Studio V2.1 engineering handoff

**Readiness: 90/100, up from the previous V2.1 score of 89/100 and V2's 85/100.** Local functional and technical interview demonstrations are **GO**. GitHub publication and public cloud deployment are **NO-GO** pending credential-owner revocation and contributor redistribution clearance.

## What changed and what ran

- Real English Windows speech with voice discovery, configured speaking rate, bounded subprocess execution and no intermediate audio file. David and Zira ran. No installed Hindi Windows Speech voice was detected. The tone remains an explicitly simulated test provider.
- Verified the complete browser path using actual local Whisper, a mock LLM and actual local spoken WAV playback. Studio now reports processing stages and supports cooperative cancellation before subsequent stages or history commits. An active inference or provider operation may finish before cancellation takes effect.
- Verified real RTX 4050 Whisper tiny FP32/FP16, base FP16, model caching and CPU-only automatic fallback. CUDA used a Torch 2.14.1+cu130 overlay. Locked CPU used Torch 2.15.0+cpu. No other project or process was modified.
- Forty-four pytest and twelve Chromium checks passed. The test ledger includes the original supplemental results and the five extended device timing checks. Coverage is 87% overall, 95% core, 85% for the provider adapters and 88% for the offline speech module. Corpus outcomes are scored separately; four English noisy variants returned no transcript.
- Locked sync, compatibility check, wheel build and installed-wheel offline speech passed. Dependency audit found no known vulnerabilities across 46 checked runtime entries. Remote CI was not run. The deterministic fixture chain and actual CPU and CUDA offline chains ran locally. The optional model-backed local chain was skipped and the live cloud chain is blocked.

## Initial V2.1 smoke measurements

| Configuration | Warm median | Warm p95 | First call | Measurement |
|---|---:|---:|---:|---|
| CPU tiny FP32 | 956 ms | 1,012 ms | 3,918 ms | Whisper, n=2 warm, same CUDA-capable Python overlay running on CPU |
| CUDA tiny FP32 | 393 ms | 416 ms | 2,149 ms | Whisper, n=2 warm, 218 MiB allocated / 244 MiB reserved peak |
| CUDA tiny FP16 | 508 ms | 513 ms | 2,909 ms | Whisper, n=2 warm, 218 MiB allocated / 244 MiB reserved peak |
| CUDA base FP16 | 792 ms | 800 ms | 2,620 ms | Whisper, n=2 warm, 572 MiB allocated / 598 MiB reserved peak |
| CPU Whisper + mock LLM + Windows Speech | 1,860 ms | 1,921 ms | 9,548 ms | Complete turn, n=4 warm |
| CUDA Whisper + mock LLM + Windows Speech | — | — | — | One warm complete turn, 1,810 ms, including 1,119 ms real TTS |

On this 11-second English clip, CUDA tiny FP32 ran about **2.43×** faster than CPU tiny FP32. Tiny FP16 ran about **1.88×** faster than the same CPU baseline and was slower than observed FP32. This is a small local smoke comparison. Model load, warm real-time factor, and raw timings are in the benchmark files. The CUDA chain's valid spoken WAV was verified in the runtime; browser E2E used CPU.

Initial FLEURS clean English (25 distinct utterances): **16.1% WER / 7.1% CER**. Clean Hindi (25 distinct): **146.9% WER / 120.0% CER**. Insertions can drive these metrics above 100%. These results indicate poor Hindi performance with tiny on this subset. Ten noisy and ten faster derivatives, plus two silence and two invalid fixtures, are reported separately. No general recognition accuracy or conversational latency claim follows.

## Release and hosting status

- Original base/public main remains `e8944cba4e5c16ef7e46d78e671ce3e0f2fa026b`. At verification, public main was the only remote branch. Local development branch is `feature/plug-play-v2`.
- V2 baseline commits: `714f532`, `7806288`. V2.1 implementation: `41646cc44258df44089feea428ae2fdd7873b602`. Evidence/docs are in the next local commit. No remote writes.
- GitHub homepage is configured for [the legacy Vercel prototype](https://geek-godzzz.vercel.app/). The legacy page rendered and a controlled microphone stream succeeded. Safe backend diagnostics returned 404. No audio/provider POST was sent. Assets examined produced no matches for the scoped credential patterns; server-side secrets and synthesis are unverified. The legacy deployment is unsuitable as a V2.1 recruiter demo.
- The historical review confirmed OpenRouter credential material and identified an Azure Speech key at both historical Azure assignments, including an offline checksum match. OpenRouter revocation and Azure regeneration remain unconfirmed; cloud configuration and fresh authorization are pending. Live OpenRouter, Azure and external custom LLM are blocked. The custom adapter still passes a real localhost fixture. Genuine optional local-model execution was deferred because no installed runtime was found.
- Original upstream has no detected license. Contributor consent and redistribution terms remain outstanding. No license was assigned. No OS voice packages or cloud services were installed, changed, or purchased.

## Readiness rubric

| Area | Score | Basis |
|---|---:|---|
| AI/ML and LLM | 19/20 | Real CPU/CUDA inference, matched Hindi retest, and calibrated noise evaluation. Hindi accuracy and live providers remain limited. |
| Functional correctness | 14/15 | Real offline voice and browser loop exercised. No compatible Hindi TTS here. |
| Reproducibility | 15/15 | Locked CPU, fresh wheel, licensed corpus provenance and isolated CUDA commands. |
| Resume claim credibility | 13/15 | Evidence-bound claims; award and contributor role need independent evidence. |
| Architecture/code | 9/10 | Reused modular V2 pipeline; cooperative rather than preemptive cancellation. |
| Documentation | 9/10 | Startup, test evidence, corpus/device methods and release checklist. |
| Testing/CI | 4/5 | Local tests and builds, no remote CI. |
| Security/privacy | 3/5 | Current controls and scan pass; historical rotation unresolved. |
| GitHub presentation | 4/5 | Actual local screenshots and updated README, public legacy deployment unresolved. |
| **Total** | **90/100** | Publication blockers override score. |

[Release notes and safe later commands](docs/RELEASE_V21.md) · [Provider and live smoke instructions](docs/PROVIDER_GUIDE.md) · [Benchmark method](docs/BENCHMARK_RESULTS.md) · [Test ledger](TEST_RESULTS.csv) · [Resume variants](FINAL_RESUME_DESCRIPTION.md)

## Hindi and noise diagnosis

The affected checkpoints are multilingual. The adapter passes the requested Hindi language and now explicitly passes the transcription task, whose prior implicit default was already transcription. Both locked FLEURS shard hashes matched. Audio and reference came from the same `hi_in` test record, and FFmpeg produced 16 kHz mono PCM16. NFC preserves Devanagari marks, and independent edit alignment reproduced the Tiny Hindi counts. Its 691 reference words produced 326 insertions, 75 deletions and 614 substitutions under the audit's alignment tie-breaking. The raw output includes Romanized Hindi, unrelated text and repeat loops. For example, sample 1797 repeatedly emitted “who is a man,” with 220 word errors on 25 reference words. The evidence points to model capacity and greedy decoding, with several large insertion outliers. With Small and three beams, sample 1797 fell to nine word errors, and sample 1807 fell from 133 to 20.

The four original English noise failures were decoded successfully before Whisper suppressed them. Noise-to-signal imbalance varied strongly because the fixture used a fixed PCM amplitude. The four failures were between −18.6 and −36.5 dB SNR. Disabling Whisper's no-speech decision for diagnosis elicited “you” on all four and did not improve aggregate WER. Beam width five on Tiny also left four empty. The application keeps both the PCM silence check and the model's no-speech threshold. The added +10 dB condition yielded 5/5 transcripts at 37.5% WER and 21.5% CER. The exact original condition again yielded 1/5 transcripts at 94.2% WER and 87.7% CER. Both exact silence and malformed-input probes rejected as intended.

### Matched Hindi results

| CUDA FP16 diagnostic, five matched Hindi clips | WER | CER |
|---|---:|---:|
| Tiny greedy | 103.3% | 91.2% |
| Base greedy | 153.7% | 156.0% |
| Small greedy | 116.3% | 55.7% |
| Small, three beams | 48.8% | 17.4% |
| Small, five beams | 49.6% | 17.2% |

The three-beam Small profile was selected for its lowest probe WER and lower beam count. The probe overlaps the full set and serves as configuration selection. The full rerun used the same 25 Hindi clips and references: **146.9% WER / 120.0% CER** (CPU Tiny FP32 greedy) → **58.8% WER / 29.1% CER** (CUDA Small FP16, three beams), an 88.1-point WER and 90.9-point CER reduction. The larger model and beam search changed together. This sample still has substantial errors, and the measured Small Hindi STT median was approximately 9.0 s. English Tiny remains at **16.1% WER / 7.1% CER** on its matched 25 clips. The default model and English decoding are preserved.

## Extended CPU and CUDA comparison

Same 11-second JFK audio, Torch 2.14.1+cu130, and English greedy decoding throughout. Each configuration ran one cold and 12 warm transcriptions. The GPU preflight deferred runs when another process appeared and retried after the device became available. No other process was changed.

| Model/device | Warm n | Median ms | p95 ms | Min ms | Max ms | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| Tiny CPU FP32 | 12 | 921.6 | 958.0 | 889.3 | 958.0 | — |
| Tiny CUDA FP32 | 12 | 337.0 | 350.5 | 321.5 | 350.5 | 218 / 244 |
| Tiny CUDA FP16 | 12 | 467.8 | 472.5 | 451.0 | 472.5 | 218 / 244 |
| Base CUDA FP16 | 12 | 767.8 | 832.9 | 509.7 | 832.9 | 419 / 426 |
| Small CUDA FP16 | 12 | 1,375.5 | 1,417.5 | 1,312.2 | 1,417.5 | 1,403 / 1,494 |

The matched Tiny FP32 median speedup was **2.73×**. Tiny FP16 was **1.97×** against the same CPU Tiny FP32 baseline. Nearest-rank p95 equals the maximum at this sample count. Cold calls, model initialization and RTF are in the [benchmark aggregate](benchmark.json). Full final ledger totals were 44 pytest and 12 Chromium passes, plus 10 supplemental passes, 5 blocked and 2 skipped. The feature branch is local and remote main was still e8944cba when checked.
