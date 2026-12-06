# Plug-Play Studio V2.1 release preparation

**Status** Local branch only. Publication and public deployment remain NO-GO. The tested local Windows demo is ready for an interview with its limitations disclosed.

## Proposed release notes

Plug-Play Studio V2.1 adds Windows offline spoken WAV output, installed voice discovery, configurable speaking rate, and real stage progress with cooperative cancellation. It verifies CPU and CUDA Whisper over the same smoke fixture, expands evaluation to English and Hindi FLEURS subsets, and preserves the deterministic tone provider for regression tests. Final defect closure adds a measured Hindi Small beam profile, a +10 dB corpus condition, and 12-warm-run comparison evidence. It includes provider fixtures, document and session checks, and reproducible evaluation commands.

V2.1 reflects December 2026 AI-assisted modernization. The August 2025 Tequity team prototype and original attribution remain in Git history. No release, remote branch, deployment, paid service or new license was created. Live OpenRouter and Azure are awaiting newly authorized credentials. English Windows voices were verified. This machine exposes no compatible Hindi speech synthesis voice.

**Proposed description** Local voice-agent workbench with Whisper CPU/CUDA, Windows offline speech, configurable LLM routing, FastAPI REST and a Python CLI.

**Suggested topics** `whisper`, `speech-to-text`, `text-to-speech`, `fastapi`, `voice-agent`, `cuda`, `azure-speech`.

## Contributor permission draft

> Hi, I’m preparing a modernized release of our August 2025 Tequity hackathon project. Do you authorize me to publish the modernized version and redistribute the original collaborative code and assets you control under my GitHub account? I’ll preserve Git history, contributor attribution and the link to the team repository. Please specify any excluded files or third-party materials, and any license terms you expressly agree to. I’ll wait for the necessary permissions before publishing or applying a license.

Get explicit authorization from the actual rights holders for the original source and any bundled team assets. No license was found on the original upstream. Third-party libraries and Whisper weights retain their own terms. FLEURS-derived transcripts and metrics are attributed under its CC BY 4.0 terms; audio and model weights are excluded from tracked files. Windows Speech is an OS component and is not distributed here.

## After approval only

Wait for documented OpenRouter revocation, Azure Speech key regeneration, contributor permission and explicit publication approval. Review the exact committed release content before running any command that publishes it. These PowerShell commands publish a new feature branch only and stop on unexpected remote state. They are instructions for later use.

```powershell
Set-Location 'D:\ResumeProjects\Plug-Play'
if ((git branch --show-current) -ne 'feature/plug-play-v2') { throw 'Wrong branch' }
if (git status --porcelain) { throw 'Working tree is dirty' }
if ((git remote get-url origin) -ne 'https://github.com/TanmayaMathur/Plug-Play.git') {
    throw 'Unexpected origin'
}
git fetch origin
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
if ((git rev-parse origin/main) -ne 'e8944cba4e5c16ef7e46d78e671ce3e0f2fa026b') {
    throw 'Remote main differs from the reviewed base'
}
git merge-base --is-ancestor origin/main HEAD
if ($LASTEXITCODE -ne 0) { throw 'Remote main has changed; review before publication' }
git ls-remote --exit-code --heads origin refs/heads/feature/plug-play-v2
if ($LASTEXITCODE -ne 2) { throw 'Remote branch already exists or remote verification failed' }
.\.venv\Scripts\python.exe scripts/scan_secrets.py
if ($LASTEXITCODE -ne 0) { throw 'Current-tree scan failed' }
git push --set-upstream origin HEAD:refs/heads/feature/plug-play-v2
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
```

A push of this branch includes its history unless publication is separately designed around an approved approach. Rotation is necessary even when no credential remains in the working tree. The commands do not merge into main or update Vercel.

## Vercel assessment and hosting plan

The repository homepage points to the original Vercel prototype. The page and its inspected assets loaded. Chromium captured known audio from a controlled microphone device. Safe GETs to `/health` and `/api/test` returned 404. The interface used the legacy `/api/process-audio` route, with no V2.1 Studio or `/v1` markers. No billable POST was sent. Playback from the hosted backend and server-side configuration remain unverified. The inspected assets had zero matches for the scoped secret patterns and the page had no matching earlier speed or accuracy claims. This URL is unsuitable for a V2.1 recruiter demo.

Vercel supports FastAPI on its Python runtime and Python HTTP response streaming. Standard Python bundles have a 500 MB uncompressed limit. Hobby Fluid compute provides 2 GB and 1 vCPU with up to 300 seconds. Standard requests and non-streaming responses have a 4.5 MB body limit. Larger bundles and request bodies have plan or feature requirements. WebSockets reached general availability in October 2026. Studio currently returns a completed JSON payload with base64 WAV and uses progress polling. [Python runtime](https://vercel.com/docs/functions/runtimes/python) · [Function limits](https://vercel.com/docs/functions/limitations) · [WebSocket availability](https://vercel.com/changelog/websocket-support-is-now-generally-available)

Windows System.Speech requires Windows and will not run in a standard Linux Python Function. Those instances have no standard CUDA allocation. Tiny and base weights alone occupy about 72 and 139 MiB, before Torch and FFmpeg. Fetching weights at cold start increases startup time. Process-local sessions and model state would be lost on instance replacement and can diverge across instances. Multipart and base64 add transport overhead.

| Option | Configuration after approval |
|---|---|
| A. Vercel frontend plus FastAPI backend | Host inference independently on HTTPS and route an approved same-origin API path or explicitly allow the frontend origin. Store provider keys at the backend. Set smaller direct limits or use a direct HTTPS upload flow for large media, and add authentication, spend limits and session persistence. |
| B. One container service | Bake compatible FFmpeg and pinned CPU dependencies into an image, using a portable TTS provider. Prewarm Whisper on a mounted model cache, use a single worker for the current process-local session store, and add proxy authentication and bounded ingress. Review persistent sessions before scaling. |
| C. Static project walkthrough and real Windows local demo | Recommended for the lowest ongoing cost. Prepare a separate static site with an approved copy of the screenshot, a labeled simulated example and local setup instructions. Set the Vercel framework preset to Other with no build command and set the output directory to the prepared static site. Publish only after authorization. Use no Function, provider keys, live recorder/upload controls or environment variables. Check links, labels and recording permissions before allowing traffic. |

The existing application and homepage were inspected read-only.
