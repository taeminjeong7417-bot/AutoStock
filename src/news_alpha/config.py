"""Application configuration models."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Global application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = Field(default="dev", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    news_api_base_url: str = Field(default="https://example-news-provider.local", alias="NEWS_API_BASE_URL")
    news_api_key: str = Field(default="replace-me", alias="NEWS_API_KEY")
    symbols: str = Field(default="AAPL,MSFT", alias="SYMBOLS")
    lookback_hours: int = Field(default=24, alias="LOOKBACK_HOURS")
    prediction_horizon_minutes: int = Field(default=60, alias="PREDICTION_HORIZON_MINUTES")
    websocket_url: str = Field(default="wss://example-stream.local", alias="WEBSOCKET_URL")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached settings instance."""

    return AppSettings()
