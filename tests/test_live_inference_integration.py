from __future__ import annotations

from collections import defaultdict, deque

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")

from news_alpha.live.inference_service import LiveInferenceService


def test_live_inference_smoke_with_mocked_websocket_events() -> None:
    svc = LiveInferenceService.__new__(LiveInferenceService)
    svc.article_seen = set()
    svc.recent_by_symbol = defaultdict(lambda: deque(maxlen=8))

    emitted: list[dict[str, object]] = []

    def _apply_finbert(df):
        x = df.copy()
        x["title_body_embedding"] = [[1.0, 0.0]]
        return x

    def _build_live_feature_row(df):
        return df

    def _predict(df):
        row = df.iloc[0]
        return {
            "event_time": "2024-01-01T00:00:00+00:00",
            "article_id": str(row["article_id"]),
            "symbol": str(row["symbol"]),
            "title": str(row["title"]),
            "direction_probs": {"down": 0.1, "flat": 0.2, "up": 0.7},
            "predicted_direction": "up",
            "predicted_signed_move_bp": 11.0,
            "confidence_score": 0.7,
        }

    def _persist_prediction(rec):
        emitted.append(rec)

    svc._apply_finbert = _apply_finbert
    svc._build_live_feature_row = _build_live_feature_row
    svc._predict = _predict
    svc._persist_prediction = _persist_prediction

    events = [
        {
            "action": "created",
            "data": {
                "id": "w1",
                "created": "2024-01-01T00:00:00Z",
                "title": "News 1",
                "body": "Body",
                "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            },
        },
        {
            "action": "updated",
            "data": {
                "id": "w1",
                "updated": "2024-01-01T00:01:00Z",
                "title": "News 1 update",
                "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            },
        },
        {
            "action": "created",
            "data": {
                "id": "w1",
                "created": "2024-01-01T00:02:00Z",
                "title": "News 1 dup",
                "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            },
        },
        {
            "action": "deleted",
            "data": {"id": "w1"},
        },
        {
            "action": "created",
            "data": {
                "id": "w1",
                "created": "2024-01-01T00:03:00Z",
                "title": "News 1 recreated",
                "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            },
        },
    ]

    import asyncio

    for event in events:
        asyncio.run(svc.handle_event(event))

    assert len(emitted) == 2
    assert emitted[0]["article_id"] == "w1"
    assert emitted[1]["article_id"] == "w1"
