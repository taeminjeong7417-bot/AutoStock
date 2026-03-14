"""NewsQuantified dataset loader, normalizer, and validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

OUTPUT_ROOT = Path("data/raw/newsquantified")

FIELD_MAP: dict[str, str] = {
    "PUBt": "publication_time",
    "RECt": "record_time",
    "Symb": "symbol",
    "Headlines": "headline",
    "30_Seconds%": "return_30_seconds_pct",
    "1_Minute%": "return_1_minute_pct",
    "5_Minutes%": "return_5_minutes_pct",
    "Result%": "result_pct",
    "Result_Vs_Index%": "result_vs_index_pct",
    "PrevClose": "prev_close",
    "DayOpen": "day_open",
    "OpenGap%": "open_gap_pct",
    "SPYLast": "spy_last",
    "ATR14": "atr14",
    "Vol_Ratio": "vol_ratio",
    "PreVWAP": "pre_vwap",
    "PostVWAP": "post_vwap",
    "Range%": "range_pct",
}

NUMERIC_COLUMNS: tuple[str, ...] = (
    "return_30_seconds_pct",
    "return_1_minute_pct",
    "return_5_minutes_pct",
    "result_pct",
    "result_vs_index_pct",
    "prev_close",
    "day_open",
    "open_gap_pct",
    "spy_last",
    "atr14",
    "vol_ratio",
    "pre_vwap",
    "post_vwap",
    "range_pct",
)


@dataclass(slots=True)
class ValidationReport:
    """Validation report for a normalized NewsQuantified frame."""

    missing_symbol_rows: int
    missing_publication_time_rows: int
    duplicate_rows: int
    invalid_numeric_cells: int

    @property
    def has_errors(self) -> bool:
        """Return True if any validation issue was found."""

        return any(
            [
                self.missing_symbol_rows,
                self.missing_publication_time_rows,
                self.duplicate_rows,
                self.invalid_numeric_cells,
            ]
        )


def load_newsquantified(source: str | Path | list[dict[str, Any]] | dict[str, Any]) -> pd.DataFrame:
    """Load NewsQuantified data from file path or API-style payload."""

    if isinstance(source, list):
        return pd.DataFrame(source)

    if isinstance(source, dict):
        for key in ("data", "results", "items"):
            value = source.get(key)
            if isinstance(value, list):
                return pd.DataFrame(value)
        return pd.DataFrame([source])

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)

    msg = f"Unsupported source format: {path}"
    raise ValueError(msg)


def _strip_percent_chars(series: pd.Series) -> pd.Series:
    return series.astype("string").str.replace("%", "", regex=False).str.strip()


def normalize_newsquantified(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Normalize NewsQuantified fields, parse UTC timestamps, and validate."""

    working = df.copy()

    available_mapping = {k: v for k, v in FIELD_MAP.items() if k in working.columns}
    working = working.rename(columns=available_mapping)

    for ts_col in ("publication_time", "record_time"):
        if ts_col in working.columns:
            working[ts_col] = pd.to_datetime(working[ts_col], utc=True, errors="coerce")

    invalid_numeric_cells = 0
    for column in NUMERIC_COLUMNS:
        if column not in working.columns:
            continue
        raw_text = _strip_percent_chars(working[column])
        parsed = pd.to_numeric(raw_text, errors="coerce")
        invalid_numeric_cells += int(parsed.isna().sum() - working[column].isna().sum())
        working[column] = parsed

    if "symbol" in working.columns:
        missing_symbol_rows = int(working["symbol"].isna().sum() + (working["symbol"].astype(str).str.strip() == "").sum())
    else:
        missing_symbol_rows = len(working)

    if "publication_time" in working.columns:
        missing_publication_time_rows = int(working["publication_time"].isna().sum())
    else:
        missing_publication_time_rows = len(working)

    duplicate_rows = 0
    dedupe_cols = [c for c in ["symbol", "publication_time", "headline"] if c in working.columns]
    if len(dedupe_cols) == 3:
        duplicate_rows = int(working.duplicated(subset=dedupe_cols, keep=False).sum())

    report = ValidationReport(
        missing_symbol_rows=missing_symbol_rows,
        missing_publication_time_rows=missing_publication_time_rows,
        duplicate_rows=duplicate_rows,
        invalid_numeric_cells=invalid_numeric_cells,
    )

    return working, report


def write_newsquantified_parquet(df: pd.DataFrame, output_root: Path = OUTPUT_ROOT) -> Path:
    """Write normalized NewsQuantified dataset to parquet output location."""

    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "newsquantified.parquet"
    df.to_parquet(output_path, engine="pyarrow", index=False)
    return output_path


def load_normalize_and_store(
    source: str | Path | list[dict[str, Any]] | dict[str, Any],
    output_root: Path = OUTPUT_ROOT,
) -> tuple[pd.DataFrame, ValidationReport, Path]:
    """End-to-end load, normalize, validate, and persist pipeline."""

    raw = load_newsquantified(source)
    normalized, report = normalize_newsquantified(raw)
    output_path = write_newsquantified_parquet(normalized, output_root=output_root)
    return normalized, report, output_path
