# Architecture and SDK

```mermaid
flowchart LR
    A[Studio browser] --> B[FastAPI local REST]
    C[CLI and Python SDK] --> D[Studio orchestration]
    B --> D
    D --> E[Bounded session store]
    D --> F[FFmpeg decode and normalize]
    F --> G[Whisper or mock STT]
    G --> H[OpenRouter, custom or mock LLM]
    E --> H
    H --> I[Windows Speech, Azure or demo tone]
    I --> D
```

FastAPI uses synchronous handler functions executed in worker threads. The Studio bounds expensive work and rejects concurrent updates to a single session. The provider registry exposes speech and chat protocols and supports adding operator-controlled agents. Customize the registry's provider objects in Python with adapters that conform to the interfaces. No request can supply a network URL, custom header, key, or system instruction.

```python
from voice_agent import Options, Studio

with Studio() as studio:
    sid = studio.sessions.create()
    studio.providers.register_agent("concise", "Answer concisely.")
    studio.attach(sid, b"Studio test notes.", "notes.txt")
    result = studio.process(sid, Options(agent="concise"), text="Summarize", speak=False)
    print(result["response"])
```

Each testable adapter owns the I/O it needs. FFmpeg reads and writes pipes only. Whisper loads and caches one model per Studio process. Context is a bounded, structured string in the prompt. It does not perform retrieval. Use one Uvicorn worker with the in-memory session store.

## V2.1 processing

Windows Speech discovery identifies locale-matched voice names from System.Speech. Each synthesis uses an isolated, timeout-bounded subprocess. Text travels over stdin as JSON and spoken WAV returns through stdout. A session tracks the current stage and cancellation through its per-turn state. FastAPI exposes that state without blocking the UI while the synchronous inference worker runs. These controls are designed around the local process and its single-worker session store.
