"""Application configuration."""
from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Database
    database_url: str = Field(default="sqlite:///./data/waiver.db")

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0")

    # MLflow
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="waiver-recommender")

    # Sentry
    sentry_dsn: str | None = Field(default=None)

    # OpenAI
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4-turbo-preview")

    # Feature flags
    enable_llm_explainer: bool = Field(default=False)

    # Monitoring
    prometheus_port: int = Field(default=9090)
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # Model serving
    model_version: str = Field(default="latest")
    cache_ttl_seconds: int = Field(default=3600)
    batch_size: int = Field(default=32)

    # Data ingestion
    nfl_data_seasons: List[int] = Field(default=[2023, 2024])
    etl_schedule: str = Field(default="0 2 * * 2")  # Tuesdays 2 AM


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
