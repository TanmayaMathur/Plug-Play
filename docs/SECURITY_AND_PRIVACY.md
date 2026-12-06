# Security and privacy

The development branch removes hardcoded provider credential assignments and tracked bytecode. Secrets come from ignored local configuration. No historical credentials were used. A path-only scan found historical matches in the two Python entry files and their compiled copies at `e8944cba`; rotation and owner confirmation are outstanding. Matching strings were not printed. This is pattern-based scanning, not proof of complete secret absence.

Studio listens on loopback, checks Host and Origin, and serves a restrictive content policy. Session tokens are randomly generated, expire, and are not stored by browser code beyond memory. The service holds short bounded histories and context in process memory. Audio streams through bounded buffers and FFmpeg pipes. It does not retain recordings by default. Selected cloud providers receive the text or document context needed for their request. Avoid sensitive material unless the provider and your environment are approved.

Custom endpoint URLs and credentials are operator-only. Host approval, resolution checks, pinned destination IP, original TLS SNI, and disabled redirects/proxies limit SSRF and credential forwarding. HTTPS verification remains enabled. The explicit loopback exception applies to services the operator controls. Endpoint TLS/DNS pinning was unit-tested with mocked HTTP and DNS; arbitrary live endpoints were not tested.

The local boundary throttles requests, bounds uploads and workers, returns redacted errors and rejects overlap within a session. It is not production authentication. A hostile document can still influence a language model, despite explicit instruction boundaries. The LLM has no tool access. Do not expose this development service publicly. For untrusted multi-user deployment, add account auth, process sandboxing for parsers, detailed load tests and explicit operational policies.

## V2.1 credential-owner actions

| Provider | Redacted location at `e8944cba` | Finding and owner action |
|---|---|---|
| OpenRouter | `app.py:33`, `hackathon_voice_agent.py:28`, corresponding historical bytecode | Credential-shaped literals were present. Validity and account ownership are unverified. The OpenRouter account administrator should revoke the exposed keys, check usage and billing, provision new credentials only where needed, and confirm revocation before publication. |
| Azure Speech | `app.py:36`, `hackathon_voice_agent.py:31` | Historical configuration was observed. Credential exposure was unconfirmed. The Azure resource administrator should inspect deployed configuration privately and rotate any key found exposed. |

Current source scanning returned zero matches for checked patterns. Historical objects still contain the earlier material. Run `python scripts/scan_secrets.py` locally. The historical result records paths and categories only. Keep .env ignored, use newly authorized credentials, and keep provider responses out of logs.

HTTP fixtures exercised direct, DNS and redirect destination restrictions, bearer scope and session isolation, size limits, timeouts, rate limits and response redaction. Explicit loopback requires operator approval. V2.1 offline speech takes Unicode as JSON via standard input to a fixed PowerShell program and emits WAV to standard output, with no temporary recordings. The subprocess has a bounded lifetime.
