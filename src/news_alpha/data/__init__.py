"""Data ingestion and persistence layer."""

from news_alpha.data.newsquantified_loader import (
    ValidationReport,
    load_newsquantified,
    load_normalize_and_store,
    normalize_newsquantified,
    write_newsquantified_parquet,
)

__all__ = [
    "ValidationReport",
    "load_newsquantified",
    "normalize_newsquantified",
    "write_newsquantified_parquet",
    "load_normalize_and_store",
]
