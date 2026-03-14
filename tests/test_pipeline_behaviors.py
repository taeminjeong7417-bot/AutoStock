from __future__ import annotations

from collections import defaultdict, deque

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from news_alpha.features.pipeline import build_finbert_catboost_training_table
from news_alpha.live.inference_service import LiveInferenceService
from news_alpha.models.label_builder import build_post_news_labels


class DummyEmbeddingBackend:
    def encode_texts(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        base = 1.0 if cache_prefix == "title" else 2.0
        return np.array([[base, float(len(t) % 5)] for t in texts], dtype=np.float32)

    def sentiment_probabilities(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        return np.tile(np.array([[0.5, 0.4, 0.1]], dtype=np.float32), (len(texts), 1))


def test_feature_generation_and_leakage_prevention() -> None:
    benzinga = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "created_at": "2024-01-02T14:31:00Z",
                "updated_at": "2024-01-02T14:32:00Z",
                "title": "AAPL update",
                "body": "body",
                "author": "Alice",
                "channel_names": ["WIIM"],
                "stock_symbols": ["AAPL", "MSFT"],
                "stock_exchanges": ["NASDAQ"],
            }
        ]
    )
    nq = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "headline": "AAPL update",
                "publication_time": "2024-01-02T14:31:00Z",
                "result_pct": 1.0,
                "post_vwap": 50.0,
            }
        ]
    )
    market = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "timestamp": "2024-01-02T14:30:00Z",
                "ret_1m_pre": 0.01,
                "ret_5m_pre": 0.02,
                "realized_vol_5m_pre": 0.2,
                "gap_open_pct": 0.1,
                "relative_volume": 1.2,
                "spread_bp": 2.0,
                "distance_to_vwap": 0.05,
                "spy_ret_1m_pre": 0.001,
                "sector_ret_1m_pre": 0.002,
            }
        ]
    )

    result = build_finbert_catboost_training_table(benzinga, nq, market, embedding_backend=DummyEmbeddingBackend())

    assert "title_embedding" in result.training_table.columns
    assert "title_body_embedding" in result.training_table.columns
    assert "sentiment_pos" in result.training_table.columns
    assert "result_pct" not in result.training_table.columns
    assert "post_vwap" not in result.training_table.columns


def test_label_generation_and_leakage_columns_removed() -> None:
    features = pd.DataFrame({"symbol": ["AAPL"], "timestamp": ["2024-01-02T14:30:00Z"], "f": [1.0]})
    returns = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "timestamp": ["2024-01-02T14:30:00Z"],
            "abnormal_return_30s_bp": [5],
            "abnormal_return_1m_bp": [20],
            "abnormal_return_5m_bp": [-20],
        }
    )

    out = build_post_news_labels(features, returns)

    assert out.loc[0, "direction"] == "up"
    assert out.loc[0, "direction_30s"] == "flat"
    assert out.loc[0, "direction_5m"] == "down"
    assert "abnormal_return_1m_bp" not in out.columns


def test_duplicate_article_handling_created_events() -> None:
    svc = LiveInferenceService.__new__(LiveInferenceService)
    svc.article_seen = set()
    svc.recent_by_symbol = defaultdict(lambda: deque(maxlen=16))

    events: list[dict[str, str]] = []

    def _apply_finbert(df):
        x = df.copy()
        x["title_body_embedding"] = [[1.0, 0.0]]
        return x

    def _build_live_feature_row(df):
        x = df.copy()
        x["symbol"] = x["symbol"].fillna("")
        return x

    def _predict(df):
        return {
            "event_time": "2024-01-01T00:00:00+00:00",
            "article_id": str(df.iloc[0]["article_id"]),
            "symbol": str(df.iloc[0]["symbol"]),
            "title": str(df.iloc[0]["title"]),
            "direction_probs": {"down": 0.1, "flat": 0.2, "up": 0.7},
            "predicted_direction": "up",
            "predicted_signed_move_bp": 12.0,
            "confidence_score": 0.7,
        }

    def _persist_prediction(record):
        events.append(record)

    svc._apply_finbert = _apply_finbert
    svc._build_live_feature_row = _build_live_feature_row
    svc._predict = _predict
    svc._persist_prediction = _persist_prediction

    created = {
        "action": "created",
        "data": {
            "id": "dup-1",
            "created": "2024-01-01T00:00:00Z",
            "title": "Headline",
            "body": "Body",
            "stocks": [{"symbol": "AAPL"}],
        },
    }

    import asyncio

    asyncio.run(svc.handle_event(created))
    asyncio.run(svc.handle_event(created))

    assert len(events) == 1
