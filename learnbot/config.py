"""Service settings, read from environment variables (and a local .env file)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: SecretStr | None = Field(default=None)
    # No default on purpose: the model is always chosen through TUTOR_MODEL.
    tutor_model: str | None = Field(default=None)
    tutor_max_tokens: int = Field(default=16000, ge=256, le=64000)
    tutor_effort: str = Field(default="medium", pattern="^(low|medium|high|xhigh|max)$")
    # Server-side refusal fallback (beta). Supported on current Opus/Sonnet/Fable models.
    tutor_refusal_fallback: bool = Field(default=True)

    # Re-ask policy for content failures.
    max_reasks: int = Field(default=2, ge=0, le=5)

    # Output length limits (characters).
    max_reply_chars: int = Field(default=2500, ge=200)

    # HintNotAnswer: optional LLM judge, only called when the rule check is unsure.
    hint_judge_enabled: bool = Field(default=False)
    hint_judge_model: str | None = Field(default=None)

    # Thresholds for the local ML validators.
    toxicity_threshold: float = Field(default=0.5, ge=0, le=1)
    jailbreak_threshold: float = Field(default=0.81, ge=0, le=1)
    topic_threshold: float = Field(default=0.5, ge=0, le=1)

    # How many earlier turns of conversation history are sent to the model.
    max_history_turns: int = Field(default=10, ge=0, le=50)

    # JSON-lines guard log. Only redacted text is ever written.
    guard_log_path: Path = Field(default=Path("logs/guard_log.jsonl"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
