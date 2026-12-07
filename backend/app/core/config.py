"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Central configuration for ReviewShield AI backend."""

    APP_NAME: str = "ReviewShield AI"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str = f"sqlite:///{(ROOT_DIR / 'reviewshield.db').as_posix()}"
    FRONTEND_ORIGIN: str = "http://localhost:5173,http://127.0.0.1:5173"

    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"

    MODEL_PATH: str = str(ROOT_DIR / "ml_artifacts")
    MAX_UPLOAD_SIZE_MB: int = 10
    SIMILARITY_THRESHOLD: float = 0.85

    RISK_LOW_THRESHOLD: int = 30
    RISK_MODERATE_THRESHOLD: int = 60
    RISK_HIGH_THRESHOLD: int = 80

    SEED_DEMO_DATA: bool = True

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.FRONTEND_ORIGIN.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
