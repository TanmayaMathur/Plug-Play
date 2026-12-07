# Technical interview guide

1. **What did the team build in 2025?** A voice-agent prototype with Flask UI, Whisper wiring, configurable LLM calls and speech synthesis adapters.
2. **What is new in V2?** A canonical FastAPI Studio, shared SDK/CLI, bounded sessions, tested provider boundaries and measured CPU evaluation.
3. **What does Whisper do?** The pretrained encoder-decoder Transformer encodes log-Mel frames and autoregressively generates tokens conditioned on language and task. This project uses pretrained weights.
4. **How is a recording normalized?** FFmpeg decodes a supported media type into 16 kHz mono PCM16 through pipes.
5. **Why 16 kHz?** Whisper expects that sampling rate. Converting at ingestion gives the adapter a predictable waveform.
6. **What is silence detection here?** A low-amplitude gate on decoded PCM, not a voice activity detector. Noise can exceed its threshold.
7. **What is WER?** Word insertions, deletions and substitutions divided by reference words.
8. **What is CER?** The same edit-distance calculation over normalized characters, divided by reference characters.
9. **Why separate cold and warm timings?** The first call includes loading the model and libraries. Later calls reuse process memory.
10. **What is RTF?** STT time divided by audio duration. A value below one means transcription completed faster than the sampled clip length.
11. **How is the model cached?** The process locks lazy initialization and reuses the same model instance. The verified file survives restarts.
12. **What does CUDA change?** The locked environment targets CPU. An independent CUDA overlay ran tiny in FP32/FP16 and base in FP16 on an RTX 4050. Synchronize GPU calls before stopping the benchmark clock. Tiny FP32 was faster than tiny FP16 on this fixture.
13. **How are OpenRouter and custom LLMs selected?** Each is an adapter using its own approved models and operator credentials.
14. **How do you verify routing?** Mock HTTPS fixtures inspect headers and models. A loopback fixture also confirms the actual HTTP transport.
15. **What does Azure receive?** Escaped SSML, an approved region and voice, and an explicit synthesis format specification.
16. **What does the offline demo output?** The V2.1 offline demo combines real Whisper, clearly labeled mock text and Windows Speech WAV. System.Speech is locale-limited, and tone is a separate test provider.
17. **How do you handle timeout and 429 responses?** Fixed transport timeouts, a bounded second attempt on selected transient outcomes, and structured failure responses.
18. **Why exclude response bodies from errors?** Upstream payloads can contain submitted context, secrets or identifying data.
19. **How do you limit audio ingress?** Bounded bytes and time, format checks, FFmpeg protocol restrictions, and a duration check after decode.
20. **How is chat memory implemented?** Bounded role/message pairs per opaque session. The most recent turns become input messages.
21. **How is document context prepared?** Parse UTF-8 text or bounded PDF/DOCX extraction, then attach a bounded structured string to the session.
22. **Is this RAG?** No retrieval or vector index is implemented. It is prompt context supplied from the attached document.
23. **Can an uploaded document inject instructions?** The prompt marks document text as untrusted. Model compliance is not guaranteed; the model has no tools.
24. **How are session tokens handled?** Random bearer capabilities in browser memory, with expiry and deletion in the service.
25. **How do you handle concurrency?** A bounded semaphore for expensive work and a per-session lock that rejects overlapping operations.
26. **How does FastAPI avoid blocking the event loop?** Sync routes execute under its thread pool; async ingress handles bounded body reads.
27. **Why retain Flask?** To preserve a narrow compatibility entry and acknowledge the original prototype while Studio uses one canonical backend.
28. **Is this streaming?** No. The API returns a completed response and an audio payload after processing finishes.
29. **How is custom endpoint SSRF limited?** Admin-only URL, exact host approval, DNS/IP checks, pinned destination, disabled redirects and separately approved local loopback.
30. **What did the browser test actually verify?** Local startup, attachment and clearing, text, uploaded and simulated microphone input, audio playback, retry and session reset.
31. **How are provider failures tested without paying for calls?** Mock HTTP transports simulate malformed output, timeouts, redirects, rate limits and authentication errors.
32. **How does CI help?** It specifies locked installation, tests, linting, typing, dependency and secret scanning and packaging. No remote CI run was claimed.
33. **What is the benchmark limitation?** The device speedup uses one 11-second English utterance and two warm runs per device. FLEURS separately covers 25 clean clips per language. Tiny's Hindi WER exceeded 100% because insertions count as errors.
34. **What blocks publication?** Owner-confirmed revocation of historical credentials and contributor/license clearance, independent of passing local tests.
35. **How would you expand evaluation?** Use multiple authorized speakers/languages, measured audio conditions, pre-registered metrics, and separate live, offline and mocked trials.

36. **What can you show in a recruiter demo?** Use the short prewarmed English upload walkthrough in the [README](../README.md). Explain that the browser measured local transcription and speech, and the middle stage used mock text. Show the raw corpus and CUDA tables if asked.
37. **How would you deploy this version?** Use the approved static walkthrough for the lowest operating cost. A live backend needs a portable speech provider, appropriate authentication and abuse limits, and durable session handling if scaled. The legacy Vercel URL still serves the original UI. See [release preparation](RELEASE_V21.md).
