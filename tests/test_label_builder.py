from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")

from news_alpha.models.label_builder import LabelConfig, build_post_news_labels


def test_build_post_news_labels_with_direct_abnormal_returns() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT", "NVDA"],
            "timestamp": [
                "2024-01-02T14:30:00Z",
                "2024-01-02T14:31:00Z",
                "2024-01-02T14:32:00Z",
            ],
            "feature_x": [1, 2, 3],
        }
    )

    returns = pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT", "NVDA"],
            "timestamp": [
                "2024-01-02T14:30:00Z",
                "2024-01-02T14:31:00Z",
                "2024-01-02T14:32:00Z",
            ],
            "abnormal_return_30s_bp": [-20, 1, 22],
            "abnormal_return_1m_bp": [-16, 0, 18],
            "abnormal_return_5m_bp": [-14, 10, 30],
        }
    )

    out = build_post_news_labels(features, returns)

    assert list(out["direction"]) == ["down", "flat", "up"]
    assert list(out["direction_30s"]) == ["down", "flat", "up"]
    assert list(out["direction_5m"]) == ["flat", "flat", "up"]
    assert out.loc[0, "signed_magnitude_1m_bp"] == -16
    assert "abnormal_return_1m_bp" not in out.columns


def test_build_post_news_labels_computes_abnormal_from_spy_and_clips() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "timestamp": ["2024-01-02T14:30:00Z"],
        }
    )
    # decimal returns -> converted to bp
    returns = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "timestamp": ["2024-01-02T14:30:00Z"],
            "stock_return_30s": [0.0005],
            "spy_return_30s": [0.0],
            "stock_return_1m": [0.0500],
            "spy_return_1m": [0.0],
            "stock_return_5m": [0.0020],
            "spy_return_5m": [0.0001],
        }
    )

    out = build_post_news_labels(features, returns, config=LabelConfig(benchmark_mode="spy"))

    assert out.loc[0, "direction_30s"] == "flat"
    assert out.loc[0, "direction"] == "up"
    assert out.loc[0, "signed_magnitude_1m_bp"] == 300.0
    assert "stock_return_1m" not in out.columns
    assert "spy_return_1m" not in out.columns


def test_build_post_news_labels_sector_benchmark_mode() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["XOM"],
            "timestamp": ["2024-01-02T14:30:00Z"],
        }
    )
    returns = pd.DataFrame(
        {
            "symbol": ["XOM"],
            "timestamp": ["2024-01-02T14:30:00Z"],
            "stock_return_1m_bp": [-5],
            "sector_return_1m_bp": [20],
            "stock_return_30s_bp": [0],
            "sector_return_30s_bp": [0],
            "stock_return_5m_bp": [0],
            "sector_return_5m_bp": [0],
        }
    )

    out = build_post_news_labels(features, returns, config=LabelConfig(benchmark_mode="sector"))

    assert out.loc[0, "direction"] == "down"
    assert out.loc[0, "signed_magnitude_1m_bp"] == -25
