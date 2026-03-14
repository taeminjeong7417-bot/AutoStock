from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")

from news_alpha.data.collect_benzinga_news import normalize_to_frame
from news_alpha.live.inference_service import normalize_benzinga_event


def test_rest_response_normalization_flat_columns() -> None:
    records = [
        {
            "id": 101,
            "created": "2024-01-01T10:00:00Z",
            "updated": "2024-01-01T10:01:00Z",
            "title": "REST headline",
            "teaser": "Teaser",
            "body": "Body",
            "author": "Alice",
            "url": "https://example.com/article",
            "channels": [{"name": "WIIM"}],
            "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            "tags": [{"name": "earnings"}],
        }
    ]

    frame = normalize_to_frame(records)

    assert frame.loc[0, "article_id"] == "101"
    assert frame.loc[0, "channel_names"] == ["WIIM"]
    assert frame.loc[0, "stock_symbols"] == ["AAPL"]
    assert frame.loc[0, "stock_exchanges"] == ["NASDAQ"]
    assert frame.loc[0, "tags"] == ["earnings"]


def test_websocket_message_normalization() -> None:
    payload = {
        "id": 202,
        "created": "2024-01-01T11:00:00Z",
        "updated": "2024-01-01T11:02:00Z",
        "title": "WS headline",
        "body": "WS body",
        "author": "Bob",
        "stocks": [{"name": "MSFT", "exchange": "NASDAQ"}],
        "channels": [{"slug": "analyst-ratings"}],
    }

    out = normalize_benzinga_event(payload)

    assert out.loc[0, "article_id"] == "202"
    assert out.loc[0, "symbol"] == "MSFT"
    assert out.loc[0, "exchange"] == "NASDAQ"
    assert out.loc[0, "channel"] == "analyst-ratings"
