"""Configuration settings for SwanGo Local-First Desktop Orchestrator (127.0.0.1:8020)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = Field(
        default="development",
        validation_alias=AliasChoices("SWANGO_ENV", "ENVIRONMENT"),
    )
    log_level: str = Field(
        default="info",
        validation_alias=AliasChoices("SWANGO_LOG_LEVEL", "LOG_LEVEL"),
    )
    host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("SWANGO_HOST"),
    )
    port: int = Field(
        default=8020,
        validation_alias=AliasChoices("SWANGO_PORT"),
    )
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "https://aldeon.app",
            "https://www.aldeon.app",
            "https://swango.aldeon.app",
            "https://swangle.aldeon.app",
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
        ],
        validation_alias=AliasChoices("SWANGO_ALLOWED_ORIGINS"),
    )
    allowed_origin_regex: str = Field(
        default=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$|^https://([a-z0-9-]+\.)?aldeon\.app$",
        validation_alias=AliasChoices("SWANGO_ALLOWED_ORIGIN_REGEX"),
    )
    allowed_origins_extra: str = Field(
        default="",
        validation_alias=AliasChoices("SWANGO_ALLOWED_ORIGINS_EXTRA"),
    )

    # Local storage (SQLite WAL + embedded DuckDB)
    data_dir: Path = Field(
        default=Path("./data"),
        validation_alias=AliasChoices("SWANGO_DATA_DIR"),
    )
    database_url: str = Field(
        default="",
        validation_alias=AliasChoices("SWANGO_DATABASE_URL"),
    )
    duckdb_path: str = Field(
        default="",
        validation_alias=AliasChoices("SWANGO_DUCKDB_PATH"),
    )
    master_key: str = Field(
        default="",
        validation_alias=AliasChoices("SWANGO_MASTER_KEY"),
    )

    # Local Ollama (loopback, trust_env=False, zero unsolicited pulls)
    ollama_url: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias=AliasChoices("SWANGO_OLLAMA_URL", "OLLAMA_URL"),
    )
    llm_fast_model: str = Field(
        default="llama3.1:latest",
        validation_alias=AliasChoices("SWANGO_LLM_FAST_MODEL"),
    )
    llm_deep_model: str = Field(
        default="qwen3.5:9b",
        validation_alias=AliasChoices("SWANGO_LLM_DEEP_MODEL"),
    )
    llm_alt_model: str = Field(
        default="qwen3.5-fast:9b",
        validation_alias=AliasChoices("SWANGO_LLM_ALT_MODEL"),
    )
    llm_vision_model: str = Field(
        default="qwen3.5-fast:9b",
        validation_alias=AliasChoices("SWANGO_LLM_VISION_MODEL"),
    )
    llm_embed_model: str = Field(
        default="",
        validation_alias=AliasChoices("SWANGO_LLM_EMBED_MODEL"),
    )
    llm_timeout_sec: float = Field(
        default=120.0,
        validation_alias=AliasChoices("SWANGO_LLM_TIMEOUT_SEC"),
    )

    # APScheduler nightly local ETL
    etl_cron_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("SWANGO_ETL_CRON_ENABLED"),
    )
    etl_cron_hour: int = Field(
        default=22,
        validation_alias=AliasChoices("SWANGO_ETL_CRON_HOUR"),
    )
    etl_cron_minute: int = Field(
        default=30,
        validation_alias=AliasChoices("SWANGO_ETL_CRON_MINUTE"),
    )
    etl_timezone: str = Field(
        default="America/Sao_Paulo",
        validation_alias=AliasChoices("SWANGO_ETL_TIMEZONE"),
    )

    @property
    def effective_allowed_origins(self) -> list[str]:
        origins = list(self.allowed_origins)
        for item in self.allowed_origins_extra.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins

    @property
    def effective_database_url(self) -> str:
        if self.database_url.strip():
            return self.database_url.strip()
        db_file = (self.data_dir / "swango.db").resolve()
        return f"sqlite:///{db_file}"

    @property
    def effective_duckdb_path(self) -> Path:
        if self.duckdb_path.strip():
            return Path(self.duckdb_path.strip()).expanduser().resolve()
        return (self.data_dir / "swango.duckdb").resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
