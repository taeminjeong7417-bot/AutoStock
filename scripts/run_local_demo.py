"""Run an end-to-end local demo on small mock datasets.

This script demonstrates:
1) mock Benzinga + NewsQuantified + market-state inputs
2) feature generation
3) label generation
4) optional CatBoost training (if dependencies are installed)
5) mocked live inference event handling
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from news_alpha.features.pipeline import build_finbert_catboost_training_table, write_training_artifacts
from news_alpha.live.inference_service import LiveInferenceService
from news_alpha.models.label_builder import build_post_news_labels


class DemoEmbeddingBackend:
    def encode_texts(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        base = 1.0 if cache_prefix == "title" else 2.0
        return np.array([[base, float(len(t) % 7)] for t in texts], dtype=np.float32)

    def sentiment_probabilities(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        return np.tile(np.array([[0.55, 0.35, 0.10]], dtype=np.float32), (len(texts), 1))


def _build_mock_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    benzinga = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "created_at": "2024-01-02T14:31:00Z",
                "updated_at": "2024-01-02T14:32:00Z",
                "title": "AAPL raises guidance",
                "body": "Demand strength continues.",
                "author": "Reporter 1",
                "channel_names": ["WIIM"],
                "stock_symbols": ["AAPL"],
                "stock_exchanges": ["NASDAQ"],
            },
            {
                "article_id": "a2",
                "created_at": "2024-01-02T14:33:00Z",
                "updated_at": "2024-01-02T14:33:30Z",
                "title": "MSFT cloud growth update",
                "body": "Azure momentum remains strong.",
                "author": "Reporter 2",
                "channel_names": ["analyst-ratings"],
                "stock_symbols": ["MSFT"],
                "stock_exchanges": ["NASDAQ"],
            },
        ]
    )

    newsquantified = pd.DataFrame(
        [
            {"symbol": "AAPL", "headline": "AAPL raises guidance", "publication_time": "2024-01-02T14:31:00Z"},
            {"symbol": "MSFT", "headline": "MSFT cloud growth update", "publication_time": "2024-01-02T14:33:00Z"},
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
                "distance_to_vwap": 0.04,
                "spy_ret_1m_pre": 0.001,
                "sector_ret_1m_pre": 0.0015,
            },
            {
                "symbol": "MSFT",
                "timestamp": "2024-01-02T14:32:00Z",
                "ret_1m_pre": -0.01,
                "ret_5m_pre": -0.015,
                "realized_vol_5m_pre": 0.18,
                "gap_open_pct": -0.05,
                "relative_volume": 0.9,
                "spread_bp": 1.8,
                "distance_to_vwap": -0.02,
                "spy_ret_1m_pre": -0.0005,
                "sector_ret_1m_pre": -0.0008,
            },
        ]
    )

    returns = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "timestamp": "2024-01-02T14:31:00Z",
                "abnormal_return_30s_bp": 8,
                "abnormal_return_1m_bp": 22,
                "abnormal_return_5m_bp": 35,
            },
            {
                "symbol": "MSFT",
                "timestamp": "2024-01-02T14:33:00Z",
                "abnormal_return_30s_bp": -20,
                "abnormal_return_1m_bp": -12,
                "abnormal_return_5m_bp": -18,
            },
        ]
    )

    return benzinga, newsquantified, market, returns


def _mock_live_inference_smoke() -> dict[str, object]:
    svc = LiveInferenceService.__new__(LiveInferenceService)
    svc.article_seen = set()
    svc.recent_by_symbol = defaultdict(lambda: deque(maxlen=8))
    captured: list[dict[str, object]] = []

    def _apply_finbert(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["title_body_embedding"] = [[1.0, 0.0]]
        return out

    def _build_live_feature_row(df: pd.DataFrame) -> pd.DataFrame:
        return df

    def _predict(df: pd.DataFrame) -> dict[str, object]:
        row = df.iloc[0]
        return {
            "event_time": "2024-01-02T14:40:00+00:00",
            "article_id": str(row["article_id"]),
            "symbol": str(row.get("symbol", "")),
            "title": str(row.get("title", "")),
            "direction_probs": {"down": 0.1, "flat": 0.3, "up": 0.6},
            "predicted_direction": "up",
            "predicted_signed_move_bp": 15.0,
            "confidence_score": 0.6,
        }

    def _persist_prediction(rec: dict[str, object]) -> None:
        captured.append(rec)

    svc._apply_finbert = _apply_finbert
    svc._build_live_feature_row = _build_live_feature_row
    svc._predict = _predict
    svc._persist_prediction = _persist_prediction

    import asyncio

    event = {
        "action": "created",
        "data": {
            "id": "live-1",
            "created": "2024-01-02T14:40:00Z",
            "title": "AAPL momentum",
            "body": "body",
            "stocks": [{"symbol": "AAPL", "exchange": "NASDAQ"}],
            "channels": [{"name": "WIIM"}],
        },
    }
    asyncio.run(svc.handle_event(event))
    return captured[0]


def main() -> None:
    out_dir = Path("artifacts/demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    benzinga, nq, market, returns = _build_mock_inputs()

    feat_result = build_finbert_catboost_training_table(
        benzinga_df=benzinga,
        newsquantified_df=nq,
        market_features_df=market,
        embedding_backend=DemoEmbeddingBackend(),
    )
    feature_paths = write_training_artifacts(feat_result, out_dir / "features")

    labeled = build_post_news_labels(feat_result.training_table, returns)
    labels_path = out_dir / "features" / "labeled_training_table.parquet"
    labeled.to_parquet(labels_path, engine="pyarrow", index=False)

    train_result: dict[str, object] = {"status": "skipped", "reason": "catboost not installed"}
    if importlib.util.find_spec("catboost") is not None:
        from news_alpha.models.train import TrainConfig, train_models

        cfg = TrainConfig(
            data_path=str(labels_path),
            output_dir=str(out_dir / "models"),
            numeric_features_path=str(feature_paths["numeric_features"]),
            categorical_features_path=str(feature_paths["categorical_features"]),
            embedding_features_path=str(feature_paths["embedding_features"]),
            classification_params={"iterations": 20, "depth": 4, "learning_rate": 0.1},
            regression_params={"iterations": 20, "depth": 4, "learning_rate": 0.1},
        )
        train_result = train_models(cfg)

    live_record = _mock_live_inference_smoke()

    summary = {
        "feature_artifacts": {k: str(v) for k, v in feature_paths.items()},
        "labels_path": str(labels_path),
        "train_result": train_result if isinstance(train_result, dict) else str(train_result),
        "live_inference_example": live_record,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
