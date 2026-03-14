from __future__ import annotations

import json
from pathlib import Path

import pytest

catboost = pytest.importorskip("catboost")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from news_alpha.models.train import TrainConfig, train_models


def test_catboost_training_smoke(tmp_path: Path) -> None:
    n = 30
    ts = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": ["AAPL"] * n,
            "session_label": ["regular"] * n,
            "title_embedding": [[0.1, 0.2]] * n,
            "title_body_embedding": [[0.2, 0.3]] * n,
            "ret_1m_pre": np.linspace(0.0, 0.02, n),
            "sentiment_pos": np.linspace(0.4, 0.6, n),
            "direction": (["down", "flat", "up"] * 10)[:n],
            "signed_magnitude_1m_bp": np.linspace(-20, 20, n),
        }
    )

    data_path = tmp_path / "train.parquet"
    df.to_parquet(data_path, engine="pyarrow", index=False)

    numeric = ["ret_1m_pre", "sentiment_pos"]
    categorical = ["symbol", "session_label"]
    embedding = ["title_embedding", "title_body_embedding"]

    (tmp_path / "numeric.json").write_text(json.dumps(numeric))
    (tmp_path / "categorical.json").write_text(json.dumps(categorical))
    (tmp_path / "embedding.json").write_text(json.dumps(embedding))

    cfg = TrainConfig(
        data_path=str(data_path),
        output_dir=str(tmp_path / "models"),
        numeric_features_path=str(tmp_path / "numeric.json"),
        categorical_features_path=str(tmp_path / "categorical.json"),
        embedding_features_path=str(tmp_path / "embedding.json"),
        classification_params={"iterations": 20, "depth": 4, "learning_rate": 0.1},
        regression_params={"iterations": 20, "depth": 4, "learning_rate": 0.1},
    )

    result = train_models(cfg)

    assert Path(result["output_dir"]).exists()
    assert (Path(result["output_dir"]) / "direction_classifier.cbm").exists()
    assert (Path(result["output_dir"]) / "magnitude_regressor.cbm").exists()
    assert "classification" in result["metrics"]
    assert "regression" in result["metrics"]
