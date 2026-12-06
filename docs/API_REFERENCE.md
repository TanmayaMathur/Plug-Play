# API

Base `http://127.0.0.1:8766`. Machine-readable schema at `GET /openapi.json`. For state or processing routes, pass the opaque token from `POST /v1/sessions` as `Authorization: Bearer <session token>`. Studio keeps it in memory until reload/reset.

| Method and path | Operation |
|---|---|
| GET /health and /ready | Local process status. |
| GET /v1/providers and /v1/models | Configured choices. |
| POST /v1/sessions | Create session. |
| GET /v1/session | Read own conversation/context preview. |
| GET /v1/session/progress | Read the session's current processing stage. |
| POST /v1/session/cancel | Request cooperative cancellation of the active turn. |
| DELETE /v1/sessions | Delete own session. |
| POST /v1/chat | JSON text, provider options, optional speak flag. |
| POST /v1/synthesize | JSON text and TTS options. |
| POST /v1/transcribe and /v1/voice/process | Multipart file and options JSON field. |
| POST /v1/context/upload | Multipart document file. |
| GET and DELETE /v1/context | Inspect or remove context. |
| GET /v1/metrics | Aggregate turn count for the local process, requiring a token. |

`{"text":"Hello","llm":"mock","model":"demo","speak":true}` exercises chat with demo tone. `/v1/voice/process` returns transcript, response, base64 audio, transport MIME and measured timings. Typical errors are 401 for missing bearer, 404 for expired/unknown sessions, 409 for overlapping own-session work, 413 for input limits, 422 for invalid input, 429 for overload/rate limits, and 502–504 for provider failures. The error body supplies a safe code and message and the response includes a request ID.

## V2.1 speech and cancellation

Supply `tts="offline"` and, optionally, an installed voice name from `GET /v1/providers` for local Windows speech. Availability follows the selected language. `tts="tone"` remains a deterministic playback fixture. The bearer token scopes progress and cancellation; cancellation is checked between stages and before committing the turn. A service call already in progress can run until it completes or reaches its timeout.
