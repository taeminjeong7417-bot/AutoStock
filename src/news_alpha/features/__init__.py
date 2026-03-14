"""Feature engineering package."""

from news_alpha.features.pipeline import (
    FeatureBuildResult,
    FinBertFeatureExtractor,
    build_finbert_catboost_training_table,
    write_training_artifacts,
)

__all__ = [
    "FeatureBuildResult",
    "FinBertFeatureExtractor",
    "build_finbert_catboost_training_table",
    "write_training_artifacts",
]
