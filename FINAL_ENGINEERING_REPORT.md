# Plug-Play Studio V2.1 engineering handoff

**Readiness: 89/100, up from V2's 85/100.** Local functional and technical interview demonstrations are **GO**. GitHub publication and public cloud deployment are **NO-GO** pending credential-owner revocation and contributor redistribution clearance.

## What changed and what ran

- Real English Windows speech with voice discovery, configured speaking rate, bounded subprocess execution and no intermediate audio file. David and Zira ran. No installed Hindi Windows Speech voice was detected. The tone remains an explicitly simulated test provider.
- Verified the complete browser path using actual local Whisper, a mock LLM and actual local spoken WAV playback. Studio now reports processing stages and supports cooperative cancellation before subsequent stages or history commits. An active inference or provider operation may finish before cancellation takes effect.
- Verified real RTX 4050 Whisper tiny FP32/FP16, base FP16, model caching and CPU-only automatic fallback. CUDA used a Torch 2.14.1+cu130 overlay. Locked CPU used Torch 2.15.0+cpu. No other project or process was modified.
- Forty-one pytest and twelve Chromium checks passed. Supplemental checks recorded five pass, zero fail, five blocked and two skipped. Coverage is 87% overall, 95% core, 85% for the provider adapters and 88% for the offline speech module. Corpus outcomes are scored separately; four English noisy variants returned no transcript.
- Locked sync, compatibility check, wheel build and installed-wheel offline speech passed. Dependency audit found no known vulnerabilities across 46 checked runtime entries. Remote CI was not run. The deterministic fixture chain and actual CPU and CUDA offline chains ran locally. The optional model-backed local chain was skipped and the live cloud chain is blocked.

## Measurements

| Configuration | Warm median | Warm p95 | First call | Measurement |
|---|---:|---:|---:|---|
| CPU tiny FP32 | 956 ms | 1,012 ms | 3,918 ms | Whisper, n=2 warm, same CUDA-capable Python overlay running on CPU |
| CUDA tiny FP32 | 393 ms | 416 ms | 2,149 ms | Whisper, n=2 warm, 218 MiB allocated / 244 MiB reserved peak |
| CUDA tiny FP16 | 508 ms | 513 ms | 2,909 ms | Whisper, n=2 warm, 218 MiB allocated / 244 MiB reserved peak |
| CUDA base FP16 | 792 ms | 800 ms | 2,620 ms | Whisper, n=2 warm, 572 MiB allocated / 598 MiB reserved peak |
| CPU Whisper + mock LLM + Windows Speech | 1,860 ms | 1,921 ms | 9,548 ms | Complete turn, n=4 warm |
| CUDA Whisper + mock LLM + Windows Speech | — | — | — | One warm complete turn, 1,810 ms, including 1,119 ms real TTS |

On this 11-second English clip, CUDA tiny FP32 ran about **2.43×** faster than CPU tiny FP32. Tiny FP16 ran about **1.88×** faster than the same CPU baseline and was slower than observed FP32. This is a small local smoke comparison. Model load, warm real-time factor, and raw timings are in the benchmark files. The CUDA chain's valid spoken WAV was verified in the runtime; browser E2E used CPU.

FLEURS clean English (25 distinct utterances): **16.1% WER / 7.1% CER**. Clean Hindi (25 distinct): **146.9% WER / 120.0% CER**. Insertions can drive these metrics above 100%. These results indicate poor Hindi performance with tiny on this subset. Ten noisy and ten faster derivatives, plus two silence and two invalid fixtures, are reported separately. No general recognition accuracy or conversational latency claim follows.

## Release and hosting status

- Original base/public main remains `e8944cba4e5c16ef7e46d78e671ce3e0f2fa026b`. At verification, public main was the only remote branch. Local development branch is `feature/plug-play-v2`.
- V2 baseline commits: `714f532`, `7806288`. V2.1 implementation: `41646cc44258df44089feea428ae2fdd7873b602`. Evidence/docs are in the next local commit. No remote writes.
- GitHub homepage is configured for [the legacy Vercel prototype](https://geek-godzzz.vercel.app/). The legacy page rendered and a controlled microphone stream succeeded. Safe backend diagnostics returned 404. No audio/provider POST was sent. Assets examined produced no matches for the scoped credential patterns; server-side secrets and synthesis are unverified. The legacy deployment is unsuitable as a V2.1 recruiter demo.
- Credential owners have not confirmed historical OpenRouter revocation/rotation. Azure historical exposure was not established; cloud configuration and newly authorized credentials are unverified. Live OpenRouter, Azure and external custom LLM are blocked. The custom adapter still passes a real localhost fixture. Genuine optional local-model execution was deferred because no installed runtime was found.
- Original upstream has no detected license. Contributor consent and redistribution terms remain outstanding. No license was assigned. No OS voice packages or cloud services were installed, changed, or purchased.

## Readiness rubric

| Area | Score | Basis |
|---|---:|---|
| AI/ML and LLM | 18/20 | Real CPU/CUDA waveform inference and bilingual evaluation. Weak Hindi tiny results, no live provider. |
| Functional correctness | 14/15 | Real offline voice and browser loop exercised. No compatible Hindi TTS here. |
| Reproducibility | 15/15 | Locked CPU, fresh wheel, licensed corpus provenance and isolated CUDA commands. |
| Resume claim credibility | 13/15 | Evidence-bound claims; award and contributor role need independent evidence. |
| Architecture/code | 9/10 | Reused modular V2 pipeline; cooperative rather than preemptive cancellation. |
| Documentation | 9/10 | Startup, test evidence, corpus/device methods and release checklist. |
| Testing/CI | 4/5 | Local tests and builds, no remote CI. |
| Security/privacy | 3/5 | Current controls and scan pass; historical rotation unresolved. |
| GitHub presentation | 4/5 | Actual local screenshots and updated README, public legacy deployment unresolved. |
| **Total** | **89/100** | Publication blockers override score. |

[Release notes and safe later commands](docs/RELEASE_V21.md) · [Provider and live smoke instructions](docs/PROVIDER_GUIDE.md) · [Benchmark method](docs/BENCHMARK_RESULTS.md) · [Test ledger](TEST_RESULTS.csv) · [Resume variants](FINAL_RESUME_DESCRIPTION.md)
