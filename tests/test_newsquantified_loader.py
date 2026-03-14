from __future__ import annotations

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from news_alpha.data.newsquantified_loader import load_normalize_and_store, normalize_newsquantified


def test_normalize_maps_columns_and_parses_utc() -> None:
    raw = pd.DataFrame(
        [
            {
                "PUBt": "2024-01-01T10:30:00Z",
                "RECt": "2024-01-01T10:31:00Z",
                "Symb": "AAPL",
                "Headlines": "Apple news",
                "30_Seconds%": "1.5%",
                "Result%": "abc",
            }
        ]
    )

    normalized, report = normalize_newsquantified(raw)

    assert "publication_time" in normalized.columns
    assert "record_time" in normalized.columns
    assert "symbol" in normalized.columns
    assert "headline" in normalized.columns
    assert str(normalized.loc[0, "publication_time"].tz) == "UTC"
    assert normalized.loc[0, "return_30_seconds_pct"] == pytest.approx(1.5)
    assert pd.isna(normalized.loc[0, "result_pct"])
    assert report.invalid_numeric_cells == 1


def test_validation_checks_missing_and_duplicates() -> None:
    raw = pd.DataFrame(
        [
            {"PUBt": "2024-01-01T10:00:00Z", "Symb": "", "Headlines": "h1"},
            {"PUBt": None, "Symb": "MSFT", "Headlines": "h2"},
            {"PUBt": "2024-01-01T10:00:00Z", "Symb": "AAPL", "Headlines": "dup"},
            {"PUBt": "2024-01-01T10:00:00Z", "Symb": "AAPL", "Headlines": "dup"},
        ]
    )

    _normalized, report = normalize_newsquantified(raw)

    assert report.missing_symbol_rows == 1
    assert report.missing_publication_time_rows == 1
    assert report.duplicate_rows == 2


def test_load_normalize_and_store_writes_parquet(tmp_path: Path) -> None:
    payload = [{"PUBt": "2024-01-01T10:00:00Z", "Symb": "NVDA", "Headlines": "chip"}]

    _df, _report, out = load_normalize_and_store(payload, output_root=tmp_path)

    assert out.exists()
    assert out.name == "newsquantified.parquet"
