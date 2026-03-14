from __future__ import annotations

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("catboost")

from news_alpha.live.inference_service import _safe_cosine, normalize_benzinga_event


def test_normalize_benzinga_event_extracts_core_fields() -> None:
    payload = {
        "id": 123,
        "created": "2024-01-01T14:30:00Z",
        "updated": "2024-01-01T14:31:00Z",
        "title": "Headline",
        "body": "Body",
        "author": "Reporter",
        "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
        "channels": [{"name": "WIIM"}],
    }

    df = normalize_benzinga_event(payload)

    assert df.loc[0, "article_id"] == "123"
    assert df.loc[0, "symbol"] == "AAPL"
    assert df.loc[0, "exchange"] == "NASDAQ"
    assert df.loc[0, "channel"] == "WIIM"


def test_safe_cosine_handles_zero_norm() -> None:
    import numpy as np

    assert str(_safe_cosine(np.array([0.0, 0.0]), np.array([1.0, 1.0]))) == "nan"
    assert _safe_cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
