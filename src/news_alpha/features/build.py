"""Feature matrix assembly placeholders."""

import pandas as pd


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready feature frame from enriched records."""

    features = df.copy()
    if "token_length" not in features.columns:
        features["token_length"] = 0
    return features
