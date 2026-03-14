"""Model inference placeholders."""

import pandas as pd

from news_alpha.models.train import TrainArtifacts


def predict_direction(artifacts: TrainArtifacts, features: pd.DataFrame) -> pd.Series:
    """Run direction predictions for incoming feature rows."""

    predictions = artifacts.model.predict(features[artifacts.feature_names])
    return pd.Series(predictions.flatten(), name="direction_pred")
