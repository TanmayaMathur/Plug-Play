# Providers

| Stage | Provider | Configuration |
|---|---|---|
| STT | Whisper | Install `whisper` extra, acquire weights, select `WHISPER_MODEL` and `WHISPER_DEVICE`. English, Hindi and auto language options are exposed. |
| STT | Mock | Fixed marked transcript after real decode and silence checks. |
| LLM | OpenRouter | `OPENROUTER_API_KEY` and an approved comma-separated `OPENROUTER_MODELS` list. |
| LLM | Custom OpenAI-compatible | `CUSTOM_LLM_BASE_URL`, `CUSTOM_LLM_ALLOWED_HOST`, `CUSTOM_LLM_MODEL`, optional `CUSTOM_LLM_API_KEY`. Private and metadata destinations are rejected. For a service you administer on localhost, explicitly opt in with `CUSTOM_LLM_ALLOW_LOOPBACK=true`. Cleartext loopback does not accept a credential. |
| LLM | Mock | Predictable response derived from the last user message. No model call. |
| TTS | Azure Speech | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`, supported Jenny or Swara voice, WAV or MP3. Studio uses WAV. |
| TTS | Windows Speech | Installed System.Speech voice matching the language. Optional `OFFLINE_SPEECH_RATE` from -10 to 10. |
| TTS | Tone | Synthesized WAV tone for confirming the playback path, with no spoken words. |

Copy `.env.example` to `.env` and populate only newly authorized credentials. Property presence indicates configured capability, not successful vendor authentication. Reported device, engines and actual processing are separate. Provider failures return structured errors with no silent substitution. Live OpenRouter, Azure and an external custom LLM service were not exercised. A real loopback HTTP fixture verified the custom adapter.

[OpenRouter API reference](https://github.com/OpenRouterTeam/docs/blob/main/api_reference/overview.mdx) · [Azure Speech REST TTS](https://learn.microsoft.com/azure/ai-services/speech-service/rest-text-to-speech)

## V2.1 live smoke with new authorization

Fixture tests cover routing, history, failure handling, retry bounds and Azure SSML/voice options. The optional live smoke makes real provider calls and requires fresh authorization for both credentials and potential charges. Select a model currently enabled for your account. Run from the repository root with the Whisper model already cached. In PowerShell 7, mask the credential entry and clear it after the run.

```powershell
$env:PLUG_PLAY_TEST_OPENROUTER_MODELS = Read-Host 'Approved OpenRouter model ID'
$env:PLUG_PLAY_TEST_OPENROUTER_API_KEY = Read-Host 'New OpenRouter key' -MaskInput
$env:PLUG_PLAY_TEST_AZURE_SPEECH_REGION = Read-Host 'Authorized Azure Speech region'
$env:PLUG_PLAY_TEST_AZURE_SPEECH_KEY = Read-Host 'New Azure Speech key' -MaskInput
try {
    .\.venv\Scripts\python.exe scripts/live-smoke.py .local/jfk.wav --language en --authorize-live-charges
} finally {
    Remove-Item Env:PLUG_PLAY_TEST_OPENROUTER_API_KEY,Env:PLUG_PLAY_TEST_AZURE_SPEECH_KEY
}
```

For an authorized Hindi check, run with a Hindi WAV and `--language hi` before clearing the credentials. For approved external custom LLM, use `--llm custom` and set fresh `PLUG_PLAY_TEST_CUSTOM_LLM_BASE_URL`, `PLUG_PLAY_TEST_CUSTOM_LLM_ALLOWED_HOST`, `PLUG_PLAY_TEST_CUSTOM_LLM_MODEL` and, if required, `PLUG_PLAY_TEST_CUSTOM_LLM_API_KEY`. Clear that key using the same method. For OpenRouter alone use `--tts tone` (requires only the two OpenRouter variables); for Azure alone use `--llm mock` (requires only the two Azure Speech variables). The smoke reads only explicit `PLUG_PLAY_TEST_*` provider variables, checks the returned WAV and prints sanitized timings. Live checks remain blocked.

## Optional genuine local LLM

No compatible runtime was installed during verification, and the loopback HTTP fixture used deterministic replies. For a later CPU-first trial, install Ollama with permission and assess free RAM and disk before pulling `qwen2.5:1.5b` (Apache 2.0). D: had about 57 GiB free and Windows reported about 5.9 GiB currently free during assessment. Preserve the other GPU workload by configuring CPU-only inference, for example build a local Ollama model from a Modelfile containing `FROM qwen2.5:1.5b` and `PARAMETER num_gpu 0`, and verify with `ollama ps` before processing audio. Bind Ollama to localhost and configure Studio with `CUSTOM_LLM_BASE_URL=http://localhost:11434/v1`, `CUSTOM_LLM_ALLOWED_HOST=localhost`, `CUSTOM_LLM_ALLOW_LOOPBACK=true` and `CUSTOM_LLM_MODEL` set to the local tag. Use Whisper, custom and offline in Studio. [Model and license](https://ollama.com/library/qwen2.5:1.5b) · [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility)

## Independent provider checks

Use PowerShell 7 after the owners authorize real requests and any resulting cost. Run only the provider you have permission to test. Ordinary Studio settings accept the same variable names without the `PLUG_PLAY_TEST_` prefix. Keep values in the process environment, and clear credentials before closing the shell.

```powershell
Set-Location 'D:\ResumeProjects\Plug-Play'
$env:PLUG_PLAY_TEST_OPENROUTER_MODELS = Read-Host 'Approved OpenRouter model ID'
$env:PLUG_PLAY_TEST_OPENROUTER_API_KEY = Read-Host 'New OpenRouter key' -MaskInput
try {
    .\.venv\Scripts\python.exe scripts/live-smoke.py .local/jfk.wav --tts tone --authorize-live-charges
} finally {
    Remove-Item Env:PLUG_PLAY_TEST_OPENROUTER_API_KEY,Env:PLUG_PLAY_TEST_OPENROUTER_MODELS
}
```

```powershell
Set-Location 'D:\ResumeProjects\Plug-Play'
$env:PLUG_PLAY_TEST_AZURE_SPEECH_REGION = Read-Host 'Authorized Azure Speech region'
$env:PLUG_PLAY_TEST_AZURE_SPEECH_KEY = Read-Host 'New Azure Speech key' -MaskInput
try {
    .\.venv\Scripts\python.exe scripts/live-smoke.py .local/jfk.wav --llm mock --authorize-live-charges
} finally {
    Remove-Item Env:PLUG_PLAY_TEST_AZURE_SPEECH_KEY,Env:PLUG_PLAY_TEST_AZURE_SPEECH_REGION
}
```

Both live checks remain blocked pending fresh authorization. The OpenRouter-only check uses the local tone fixture for its audio leg. The Azure-only check uses deterministic mock text and verifies the Azure WAV. [OpenRouter authentication](https://openrouter.ai/docs/api/reference/authentication) · [Azure Speech REST TTS](https://learn.microsoft.com/azure/ai-services/speech-service/rest-text-to-speech)
