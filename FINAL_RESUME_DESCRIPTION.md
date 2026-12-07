# Resume drafts

**Plug-Play — Modular Voice-Agent Framework**

August 2025 Tequity Hackathon team prototype. December 2026 AI-assisted modernization, verified locally. The Runner-Up and Team Leader details are user-supplied. Use them if you can support them with your own records. The public GitHub link currently points to the original team prototype.

| Role | Bullet 1 | Bullet 2 |
|---|---|---|
| AI/ML Engineer | Modernized a Python speech pipeline with FFmpeg preprocessing and cached Whisper inference, verifying CPU fallback and FP32/FP16 on an RTX 4050 with 12 warm benchmark trials per configuration. | Evaluated Whisper tiny on 25 English and 25 Hindi FLEURS utterances and measured corpus WER/CER, real-time factor and peak CUDA memory. |
| Generative AI Engineer | Modernized a modular voice-agent pipeline with local Whisper, Windows offline speech and session-scoped dialogue with PDF, DOCX and TXT context. | Tested OpenRouter, custom OpenAI-compatible and Azure Speech adapters using controlled HTTP fixtures. |
| AI Quality Engineer | Verified the local voice workflow with 44 passing pytest tests and 12 Chromium checks, reaching 87% overall and 95% pipeline coverage. | Measured English and Hindi transcription errors and latency on FLEURS, including calibrated noise, speed and invalid-input cases. |
| Software Development Engineer | Unified the voice workflow across FastAPI REST, a Python SDK, CLI and responsive Studio, with actual local Whisper and Windows speech playback. | Added expiring sessions, bounded uploads, progress and cancellation, and verified the locked installation and packaged wheel. |

Verified stack includes Python, FastAPI, Whisper, PyTorch/CUDA, FFmpeg, Windows System.Speech, HTTPX, pytest, Chromium, HTML, CSS, and JavaScript. Use one role's two bullets. The legacy Vercel link is unsuitable for showing V2.1.

## Overleaf example

```latex
\documentclass{article}
\usepackage[hidelinks]{hyperref}
\begin{document}
\noindent\textbf{Plug-Play --- Modular Voice-Agent Framework}
\hfill \href{https://github.com/TanmayaMathur/Plug-Play}{GitHub (team prototype)}\\
\textit{Team prototype: August 2025. Local modernization: December 2026.}
\begin{itemize}
  \item Modernized a Python voice-agent pipeline with FastAPI, local
  Whisper transcription, and Windows offline speech synthesis.
  \item Verified CPU and RTX 4050 CUDA inference and evaluated
  English and Hindi transcription on 50 clean FLEURS utterances.
\end{itemize}
\end{document}
```
