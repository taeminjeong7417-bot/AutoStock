from __future__ import annotations

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from news_alpha.data.collect_benzinga_news import normalize_to_frame, write_partitioned_parquet


def test_normalize_to_frame_columns() -> None:
    records = [
        {
            "id": 123,
            "created": "2024-01-01T12:00:00Z",
            "updated": "2024-01-01T13:00:00Z",
            "title": "Example",
            "channels": [{"name": "WIIM"}],
            "stocks": [{"name": "AAPL", "exchange": "NASDAQ"}],
            "tags": [{"name": "earnings"}],
        }
    ]

    df = normalize_to_frame(records)

    assert "article_id" in df.columns
    assert "channel_names" in df.columns
    assert df.loc[0, "article_id"] == "123"


def test_write_partitioned_parquet(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "article_id": ["1"],
            "created_at": [pd.Timestamp("2024-01-02T00:00:00Z")],
            "updated_at": [pd.Timestamp("2024-01-02T01:00:00Z")],
            "title": ["Title"],
            "teaser": [""],
            "body": [""],
            "author": [""],
            "url": [""],
            "channel_names": [["WIIM"]],
            "stock_symbols": [["AAPL"]],
            "stock_exchanges": [["NASDAQ"]],
            "tags": [["earnings"]],
            "raw_json": ["{}"],
        }
    )

    outputs = write_partitioned_parquet(df, output_root=tmp_path)

    assert len(outputs) == 1
    assert outputs[0].exists()
    assert "date=2024-01-02" in str(outputs[0])
