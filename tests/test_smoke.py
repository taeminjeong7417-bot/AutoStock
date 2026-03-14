"""Basic smoke tests for project skeleton."""

import pytest


pydantic = pytest.importorskip("pydantic")
pytest.importorskip("pydantic_settings")

from news_alpha.config import AppSettings


def test_settings_defaults() -> None:
    settings = AppSettings()
    assert settings.app_env
    assert settings.log_level
