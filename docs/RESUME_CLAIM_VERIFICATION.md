# Resume claim verification

| Claim | Status | Implementation and evidence |
|---|---|---|
| Python modular voice-agent framework | VERIFIED | `voice_agent/core.py` and `providers.py` share orchestration across SDK, CLI and web; mocked and local spoken-audio turns ran. |
| Whisper transcription | VERIFIED (local, scoped) | `providers.py` cached adapter; JFK smoke fixture, 25 English and 25 Hindi FLEURS clips, and real CUDA runs. Tiny Hindi error rates were high. |
| OpenRouter integration | PARTIALLY VERIFIED | Real protocol adapter, credential isolation, model and failure fixtures. Live authorization not tested. |
| Custom configurable LLM | PARTIALLY VERIFIED | OpenAI-compatible contract, host allowlist, DNS pinning, context and history assertions; actual loopback fixture exercised HTTP; model-backed or external runtime unverified. |
| Azure Speech synthesis | PARTIALLY VERIFIED | HTTPS REST adapter and SSML escaping, format/key/voice validation via test doubles. No live synthesis. |
| Flask | VERIFIED for legacy boundary only | `app.py` now supplies legacy localhost health/status routes. It is not V2's canonical framework. |
| REST/FastAPI | VERIFIED | `web.py`, OpenAPI and loopback browser/session tests. |
| Streaming, trained models, general accuracy guarantees | NOT VERIFIED | No streaming path or training implementation; the evaluation covers a small bilingual subset and a single recording for the device comparison. |

Prefer “Modernized a modular voice-agent prototype with local Whisper transcription, configurable LLM routing and a tested Azure Speech adapter.” Avoid implying paid live verification, custom training or universal speed. See the final resume variants for role-specific phrasing.

V2.1 adds a verified Windows System.Speech path for English. Hindi offline speech was unavailable. The initial 2.43× device result used two warm runs per device on the same 11-second fixture. Use the final extended result and its sample count when citing performance. Cite the branch's local status where relevant. See [role-specific resume entries](../FINAL_RESUME_DESCRIPTION.md).

Final defect closure expanded the device timing evidence to 12 warm repetitions per measured configuration. It checked original and calibrated noise conditions and used the same 25 Hindi utterances to retest a larger multilingual checkpoint. The default English path retained its original checkpoint and decoding policy. See the [final engineering report](../FINAL_ENGINEERING_REPORT.md) for the measured error rates and remaining speech limitations.
