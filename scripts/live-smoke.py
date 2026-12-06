"""Opt-in paid-provider smoke. Never reads the project .env."""

import argparse
import json
import os
from pathlib import Path

from voice_agent import Options, Settings, Studio
from voice_agent.errors import StudioError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--llm", choices=["openrouter", "custom"], default="openrouter")
    parser.add_argument("--language", choices=["en", "hi"], default="en")
    parser.add_argument("--authorize-live-charges", action="store_true")
    args = parser.parse_args()
    if not args.authorize_live_charges:
        parser.error("Explicit authorization for billed provider calls is required.")
    provider_fields = (
        ["openrouter_api_key", "openrouter_models"]
        if args.llm == "openrouter"
        else ["custom_llm_base_url", "custom_llm_allowed_host", "custom_llm_model"]
    )
    fields = provider_fields + ["azure_speech_key", "azure_speech_region"]
    config = {key: os.environ.get("PLUG_PLAY_TEST_" + key.upper()) for key in fields}
    if not all(config.values()):
        parser.error("Set newly authorized PLUG_PLAY_TEST_* provider settings.")
    if args.llm == "custom":
        key = os.environ.get("PLUG_PLAY_TEST_CUSTOM_LLM_API_KEY")
        if key:
            config["custom_llm_api_key"] = key
    settings = Settings.model_validate(config)
    with args.audio.open("rb") as audio:
        source = audio.read(settings.max_upload_bytes + 1)
    try:
        with Studio(settings) as studio:
            result = studio.process(
                studio.sessions.create(),
                Options(stt="whisper", llm=args.llm, tts="azure", language=args.language),
                audio=source,
            )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "n": 1,
                    "successes": 1,
                    "failures": 0,
                    "providers": result["providers"],
                    "timings_ms": result["timings_ms"],
                }
            )
        )
    except StudioError as exc:
        print(json.dumps({"status": "FAIL", "n": 1, "successes": 0, "failures": 1, "error": exc.code}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
