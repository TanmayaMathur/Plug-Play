# Providers

| Stage | Provider | Configuration |
|---|---|---|
| STT | Whisper | Install `whisper` extra, acquire weights, select `WHISPER_MODEL` and `WHISPER_DEVICE`. English, Hindi and auto language options are exposed. |
| STT | Mock | Fixed marked transcript after real decode and silence checks. |
| LLM | OpenRouter | `OPENROUTER_API_KEY` and an approved comma-separated `OPENROUTER_MODELS` list. |
| LLM | Custom OpenAI-compatible | `CUSTOM_LLM_BASE_URL`, `CUSTOM_LLM_ALLOWED_HOST`, `CUSTOM_LLM_MODEL`, optional `CUSTOM_LLM_API_KEY`. Private and metadata destinations are rejected. For a service you administer on localhost, explicitly opt in with `CUSTOM_LLM_ALLOW_LOOPBACK=true`. Cleartext loopback does not accept a credential. |
| LLM | Mock | Predictable response derived from the last user message. No model call. |
| TTS | Azure Speech | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`, supported Jenny or Swara voice, WAV or MP3. Studio uses WAV. |
| TTS | Tone | Synthesized WAV tone for confirming the playback path, with no spoken words. |

Copy `.env.example` to `.env` and populate only newly authorized credentials. Property presence indicates configured capability, not successful vendor authentication. Reported device, engines and actual processing are separate. Provider failures return structured errors with no silent substitution. Live OpenRouter, Azure and an external custom LLM service were not exercised. A real loopback HTTP fixture verified the custom adapter.

[OpenRouter API reference](https://github.com/OpenRouterTeam/docs/blob/main/api_reference/overview.mdx) · [Azure Speech REST TTS](https://learn.microsoft.com/azure/ai-services/speech-service/rest-text-to-speech)
