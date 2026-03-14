from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from news_alpha.features.pipeline import (
    FeatureBuildResult,
    build_finbert_catboost_training_table,
    write_training_artifacts,
)


class DummyEmbeddingBackend:
    def encode_texts(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        base = 1.0 if cache_prefix == "title" else 2.0
        return np.array([[base, float(len(t) % 7)] for t in texts], dtype=np.float32)

    def sentiment_probabilities(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        return np.tile(np.array([[0.6, 0.3, 0.1]], dtype=np.float32), (len(texts), 1))


def _sample_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    benzinga = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "created_at": "2024-01-02T14:31:00Z",
                "updated_at": "2024-01-02T14:35:00Z",
                "title": "AAPL update",
                "body": "Strong demand",
                "author": "Alice",
                "channel_names": ["WIIM"],
                "stock_symbols": ["AAPL"],
                "stock_exchanges": ["NASDAQ"],
            },
            {
                "article_id": "a2",
                "created_at": "2024-01-02T14:36:00Z",
                "updated_at": "2024-01-02T14:36:10Z",
                "title": "AAPL follow-up",
                "body": "More context",
                "author": "Alice",
                "channel_names": ["WIIM"],
                "stock_symbols": ["AAPL", "MSFT"],
                "stock_exchanges": ["NASDAQ"],
            },
        ]
    )

    nq = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "headline": "AAPL update",
                "publication_time": "2024-01-02T14:31:00Z",
                "result_pct": 1.2,
                "post_vwap": 188.0,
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
                "realized_vol_5m_pre": 0.15,
                "gap_open_pct": 0.3,
                "relative_volume": 1.1,
                "spread_bp": 2.5,
                "distance_to_vwap": 0.05,
                "spy_ret_1m_pre": 0.002,
                "sector_ret_1m_pre": 0.003,
            }
        ]
    )
    return benzinga, nq, market


def test_feature_pipeline_builds_expected_columns() -> None:
    benzinga, nq, market = _sample_inputs()
    result = build_finbert_catboost_training_table(
        benzinga_df=benzinga,
        newsquantified_df=nq,
        market_features_df=market,
        embedding_backend=DummyEmbeddingBackend(),
    )

    df = result.training_table
    assert "title_embedding" in df.columns
    assert "title_body_embedding" in df.columns
    assert "sentiment_pos" in df.columns
    assert "session_label" in df.columns
    assert "is_multi_ticker" in df.columns
    assert "similarity_to_previous_news_same_symbol" in df.columns
    assert "result_pct" not in df.columns
    assert "post_vwap" not in df.columns

    assert "symbol" in result.categorical_features
    assert "ret_1m_pre" in result.numeric_features
    assert result.embedding_features == ["title_embedding", "title_body_embedding"]


def test_write_training_artifacts(tmp_path: Path) -> None:
    frame = pd.DataFrame({"symbol": ["AAPL"], "title_embedding": [[1.0, 2.0]], "title_body_embedding": [[3.0, 4.0]]})
    result = FeatureBuildResult(
        training_table=frame,
        numeric_features=["ret_1m_pre"],
        categorical_features=["symbol"],
        embedding_features=["title_embedding", "title_body_embedding"],
    )

    outputs = write_training_artifacts(result, output_dir=tmp_path)

    assert outputs["training_table"].exists()
    assert outputs["numeric_features"].exists()
    assert json.loads(outputs["embedding_features"].read_text()) == ["title_embedding", "title_body_embedding"]
