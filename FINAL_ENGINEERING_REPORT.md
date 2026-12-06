# Plug-Play Studio V2 engineering handoff

**Local implementation delivered. Publication verdict: NO-GO pending credential rotation and contributor/licensing clearance.** The original repository remains at the audited snapshot until an explicitly approved publication. This report covers local V2, not a claim about the historical hackathon build.

- Baseline: `e8944cba4e5c16ef7e46d78e671ce3e0f2fa026b`. Branch: `feature/plug-play-v2`.
- Main commit and evidence commit are available in the local branch log. No remote push, merge, rewrite or deployment.
- Implemented a local FastAPI Studio, installable CLI/SDK, one shared audio/text pipeline, bounded FFmpeg, cached Whisper, provider adapters, document context and session lifecycle. The old Flask entry is a small compatibility service. Missing live configuration fails explicitly.
- Configuration omits provider secrets from source and browser state. Host/Origin restrictions, DNS pinning, no redirects, bounded body/audio/document processing, rate limits, safe errors and session lock/isolation tests are in place. Historic credential patterns remain reachable by design under the no-rewrite instruction. Owners need to rotate/revoke.
- CPU: Python 3.11.15, Torch 2.15.0+cpu, FFmpeg 8.1. This run exercised local Whisper tiny in the shared voice pipeline. CUDA, Hindi evaluation beyond language configuration, natural offline TTS, WebSockets/streaming and RAG are outside verified scope. Live cloud integration was blocked by lack of authorized test credentials.
- Test evidence: **33 pytest cases + 10 Chromium checks passed**, zero final failures. Test ledger also records **3 blocked** and **2 skipped**. The offline demo and installed wheel were exercised. Coverage: **86% overall**, core 95%, adapters 86%, SSRF helper 97%. The planned GitHub Actions workflow has not run remotely.
- Audit: pip-audit reported no known vulnerabilities for 46 runtime package entries audited across core, Whisper and legacy extras. This does not establish that underlying programs or all inputs are safe. Historical credential exposure and licensing remain blockers.

## Measured results

| Pipeline | Warm n | Warm median | Warm p95 | First call |
|---|---:|---:|---:|---:|
| Mock STT + mock LLM + tone | 11 | 106.7 ms | 115.9 ms | 112.3 ms |
| Actual CPU Whisper tiny + mock LLM + tone | 6 | 1,121.1 ms | 1,239.7 ms | 6,633.5 ms |

The same public JFK English fixture was evaluated clean, with fixed noise and at 1.2× playback speed. The three variants scored 0 WER and 0 CER under the documented normalization. Silence was rejected. The evaluation's maximum process working set was approximately 513 MiB. These are scoped results for one underlying utterance, not a general accuracy or cloud conversational latency estimate.

## Readiness score

| Area | Score | Reason |
|---|---:|---|
| AI/ML and LLM | 17/20 | Local inference and three LLM paths; live-cloud performance and broad language evaluation missing. |
| Functional correctness | 13/15 | Real local pipeline and browser exercised; tone rather than natural offline synthesis. |
| Reproducibility | 14/15 | Locked CPU setup and installed wheel verified on Windows. Linux/CUDA not exercised. |
| Resume claim credibility | 13/15 | Claims scoped to evidence; personal role and live vendor operation need independent confirmation. |
| Architecture and code quality | 9/10 | Shared core and adapter boundaries with guards; no production deployment safety claim. |
| Documentation | 9/10 | Setup, APIs, provider scope, evidence and attribution notes. |
| Testing and CI/CD | 4/5 | Local tests, browser, audit and package checks; no remote CI evidence. |
| Security and privacy | 3/5 | Current controls tested. Historic key rotation and multi-user isolation beyond local sessions outstanding. |
| GitHub presentation | 3/5 | Local README and actual screenshots. Unchanged public snapshot and unresolved licensing. |
| **Total** | **85/100** | Publication hard gates override the numerical score. |

Suggested GitHub description after release approval: “Local voice-agent workbench with Whisper, configurable LLM providers, Azure Speech adapter, FastAPI REST, and a Python CLI.” Possible topics: `voice-agent`, `whisper`, `fastapi`, `speech-to-text`, `azure-speech`, `llm`.

Evidence: [test ledger](TEST_RESULTS.csv), [latency rows](BENCHMARK_RESULTS.csv), [speech evaluation](SPEECH_EVALUATION_RESULTS.csv), [benchmark aggregate](benchmark.json), [local desktop capture](docs/studio-screenshot.png), [mobile viewport capture](docs/studio-mobile.png), [resume entries](FINAL_RESUME_DESCRIPTION.md).

Implementation commit: `714f5322dee8f22c3c7d736bdfa4dc8df2bbcf30`. Documentation and measured evidence are recorded in the following local commit.
