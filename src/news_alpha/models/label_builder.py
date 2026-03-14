"""Label builder for post-news return prediction tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

BenchmarkMode = Literal["spy", "sector"]

FORWARD_RETURN_SOURCE_COLUMNS: set[str] = {
    "abnormal_return_30s_bp",
    "abnormal_return_1m_bp",
    "abnormal_return_5m_bp",
    "stock_return_30s_bp",
    "stock_return_1m_bp",
    "stock_return_5m_bp",
    "benchmark_return_30s_bp",
    "benchmark_return_1m_bp",
    "benchmark_return_5m_bp",
    "sector_return_30s_bp",
    "sector_return_1m_bp",
    "sector_return_5m_bp",
    "spy_return_30s_bp",
    "spy_return_1m_bp",
    "spy_return_5m_bp",
}


@dataclass(slots=True)
class LabelConfig:
    down_threshold_bp: float = -15.0
    up_threshold_bp: float = 15.0
    magnitude_clip_bp: float = 300.0
    benchmark_mode: BenchmarkMode = "spy"


def _to_bp(series: pd.Series) -> pd.Series:
    """Convert decimal returns to basis points if needed."""

    name = str(series.name or "")
    if name.endswith("_bp"):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series, errors="coerce") * 10000.0


def _direction_from_bp(values: pd.Series, down_threshold_bp: float, up_threshold_bp: float) -> pd.Series:
    out = pd.Series(index=values.index, dtype="string")
    out.loc[values <= down_threshold_bp] = "down"
    out.loc[(values > down_threshold_bp) & (values < up_threshold_bp)] = "flat"
    out.loc[values >= up_threshold_bp] = "up"
    return out


def _resolve_benchmark_returns(
    returns: pd.DataFrame,
    horizon: str,
    benchmark_mode: BenchmarkMode,
) -> pd.Series:
    """Resolve benchmark returns in bp for selected mode and horizon."""

    if benchmark_mode == "spy":
        for col in [f"benchmark_return_{horizon}_bp", f"spy_return_{horizon}_bp", f"benchmark_return_{horizon}", f"spy_return_{horizon}"]:
            if col in returns.columns:
                return _to_bp(returns[col].rename(col))
        return pd.Series(np.nan, index=returns.index)

    for col in [f"benchmark_return_{horizon}_bp", f"sector_return_{horizon}_bp", f"benchmark_return_{horizon}", f"sector_return_{horizon}"]:
        if col in returns.columns:
            return _to_bp(returns[col].rename(col))
    return pd.Series(np.nan, index=returns.index)


def _resolve_stock_return(returns: pd.DataFrame, horizon: str) -> pd.Series:
    for col in [f"stock_return_{horizon}_bp", f"stock_ret_{horizon}_bp", f"stock_return_{horizon}", f"stock_ret_{horizon}"]:
        if col in returns.columns:
            return _to_bp(returns[col].rename(col))
    return pd.Series(np.nan, index=returns.index)


def _resolve_abnormal_return(
    returns: pd.DataFrame,
    horizon: str,
    benchmark_mode: BenchmarkMode,
) -> pd.Series:
    direct_col = f"abnormal_return_{horizon}_bp"
    if direct_col in returns.columns:
        return _to_bp(returns[direct_col].rename(direct_col))

    stock = _resolve_stock_return(returns, horizon=horizon)
    bench = _resolve_benchmark_returns(returns, horizon=horizon, benchmark_mode=benchmark_mode)
    return stock - bench


def build_post_news_labels(
    feature_df: pd.DataFrame,
    post_news_returns_df: pd.DataFrame,
    config: LabelConfig | None = None,
) -> pd.DataFrame:
    """Build leakage-safe labels for 30s/1m/5m post-news horizons.

    Expected keys in both dataframes: `symbol`, `timestamp`.
    """

    cfg = config or LabelConfig()

    features = feature_df.copy()
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True, errors="coerce")

    returns = post_news_returns_df.copy()
    returns["timestamp"] = pd.to_datetime(returns["timestamp"], utc=True, errors="coerce")

    if "symbol" not in returns.columns or "timestamp" not in returns.columns:
        raise ValueError("post_news_returns_df must contain 'symbol' and 'timestamp'")

    merged = features.merge(
        returns,
        on=["symbol", "timestamp"],
        how="left",
        suffixes=("", "_label_src"),
    )

    abnormal_30s = _resolve_abnormal_return(merged, horizon="30s", benchmark_mode=cfg.benchmark_mode)
    abnormal_1m = _resolve_abnormal_return(merged, horizon="1m", benchmark_mode=cfg.benchmark_mode)
    abnormal_5m = _resolve_abnormal_return(merged, horizon="5m", benchmark_mode=cfg.benchmark_mode)

    merged["direction_30s"] = _direction_from_bp(abnormal_30s, cfg.down_threshold_bp, cfg.up_threshold_bp)
    merged["direction"] = _direction_from_bp(abnormal_1m, cfg.down_threshold_bp, cfg.up_threshold_bp)
    merged["direction_5m"] = _direction_from_bp(abnormal_5m, cfg.down_threshold_bp, cfg.up_threshold_bp)

    merged["signed_magnitude_1m_bp"] = abnormal_1m.clip(-cfg.magnitude_clip_bp, cfg.magnitude_clip_bp)

    leakage_cols = [c for c in merged.columns if c in FORWARD_RETURN_SOURCE_COLUMNS]
    leakage_cols += [c for c in merged.columns if c.endswith("_label_src")]
    if leakage_cols:
        merged = merged.drop(columns=sorted(set(leakage_cols)))

    return merged
