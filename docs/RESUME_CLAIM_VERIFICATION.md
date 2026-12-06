# Resume claim verification

| Claim | Status | Implementation and evidence |
|---|---|---|
| Python modular voice-agent framework | VERIFIED | `voice_agent/core.py` and `providers.py` share orchestration across SDK, CLI and web; mocked full speech turn ran. |
| Whisper transcription | VERIFIED (local, scoped) | `providers.py` cached adapter; public English fixture and variants with real tiny CPU model. Hindi and CUDA remain unverified in this environment. |
| OpenRouter integration | PARTIALLY VERIFIED | Real protocol adapter, credential isolation, model and failure fixtures. Live authorization not tested. |
| Custom configurable LLM | PARTIALLY VERIFIED | OpenAI-compatible contract, host allowlist, DNS pinning, context and history assertions; live custom endpoint not tested. |
| Azure Speech synthesis | PARTIALLY VERIFIED | HTTPS REST adapter and SSML escaping, format/key/voice validation via test doubles. No live synthesis. |
| Flask | VERIFIED for legacy boundary only | `app.py` now supplies legacy localhost health/status routes. It is not V2's canonical framework. |
| REST/FastAPI | VERIFIED | `web.py`, OpenAPI and loopback browser/session tests. |
| Streaming, trained models, general accuracy guarantees | NOT VERIFIED | No streaming path or training implementation; evaluation was scoped to one public English utterance and derivatives. |

Prefer “Modernized a modular voice-agent prototype with local Whisper transcription, configurable LLM routing and a tested Azure Speech adapter.” Avoid implying paid live verification, custom training or universal speed. See the final resume variants for role-specific phrasing.
