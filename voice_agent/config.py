"""Runtime configuration. Provider credentials are injected by the operator."""

import os
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints

Host = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9.-]+$", max_length=253)]
Region = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]{2,32}$")]


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    openrouter_api_key: SecretStr | None = None
    openrouter_models: str = "openai/gpt-4o-mini"
    azure_speech_key: SecretStr | None = None
    azure_speech_region: Region | None = None
    custom_llm_api_key: SecretStr | None = None
    custom_llm_base_url: str | None = None
    custom_llm_model: str | None = None
    custom_llm_allowed_host: Host | None = None
    custom_llm_allow_loopback: bool = False
    whisper_model: Literal["tiny", "base", "small"] = "tiny"
    whisper_device: Literal["cpu", "cuda", "auto"] = "cpu"
    whisper_precision: Literal["auto", "fp32", "fp16"] = "auto"
    whisper_cache: str = ".cache/whisper"
    offline_speech_rate: int = Field(0, ge=-10, le=10)
    max_audio_seconds: int = Field(30, ge=1, le=90)
    max_upload_bytes: int = Field(5_242_880, ge=1024, le=10_485_760)
    max_sessions: int = Field(128, ge=1, le=512)
    session_ttl_s: int = Field(1800, ge=5, le=86400)
    max_workers: int = Field(2, ge=1, le=8)
    provider_timeout_s: float = Field(12, ge=0.1, le=30)
    rate_per_minute: int = Field(30, ge=1, le=300)

    @classmethod
    def from_env(cls) -> "Settings":
        from dotenv import dotenv_values

        file_values = dotenv_values(".env", interpolate=False)
        values = {
            k: os.environ.get(k, file_values.get(k)) for k in (name.upper() for name in cls.model_fields)
        }
        return cls.model_validate({k.lower(): v for k, v in values.items() if v not in (None, "")})

    def models(self) -> list[str]:
        return [v.strip() for v in self.openrouter_models.split(",") if v.strip()][:20]
