from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("catboost")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from news_alpha.models.train import TrainConfig, _time_split


def test_time_split_is_ordered_no_shuffle() -> None:
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=10, tz="UTC"), "x": range(10)})
    train_df, valid_df, test_df = _time_split(df, train_fraction=0.6, valid_fraction=0.2)

    assert list(train_df["x"]) == [0, 1, 2, 3, 4, 5]
    assert list(valid_df["x"]) == [6, 7]
    assert list(test_df["x"]) == [8, 9]


def test_train_config_round_trip(tmp_path: Path) -> None:
    cfg = TrainConfig(data_path="data.parquet")
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg.__dict__))
    loaded = json.loads(p.read_text())
    assert loaded["data_path"] == "data.parquet"
