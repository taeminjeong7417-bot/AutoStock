"""Text feature extraction placeholders."""

import numpy as np
import pandas as pd
from transformers import AutoTokenizer


def tokenize_headlines(df: pd.DataFrame, model_name: str = "distilbert-base-uncased") -> pd.DataFrame:
    """Tokenize headlines and return simple token-length features."""

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts = df.get("headline", pd.Series(dtype=str)).fillna("").astype(str)
    lengths = np.array([len(tokenizer.tokenize(text)) for text in texts], dtype=np.int32)
    result = df.copy()
    result["token_length"] = lengths
    return result
