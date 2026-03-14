"""Feature engineering pipeline for FinBERT + CatBoost training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

LEAKAGE_COLUMNS: set[str] = {
    "30_Seconds%",
    "1_Minute%",
    "5_Minutes%",
    "Result%",
    "Result_Vs_Index%",
    "PostVWAP",
    "return_30_seconds_pct",
    "return_1_minute_pct",
    "return_5_minutes_pct",
    "result_pct",
    "result_vs_index_pct",
    "post_vwap",
}

REQUIRED_MARKET_FEATURES: list[str] = [
    "ret_1m_pre",
    "ret_5m_pre",
    "realized_vol_5m_pre",
    "gap_open_pct",
    "relative_volume",
    "spread_bp",
    "distance_to_vwap",
    "spy_ret_1m_pre",
    "sector_ret_1m_pre",
]


class EmbeddingBackend(Protocol):
    def encode_texts(self, texts: list[str], cache_prefix: str) -> np.ndarray: ...

    def sentiment_probabilities(self, texts: list[str], cache_prefix: str) -> np.ndarray: ...


class FinBertFeatureExtractor:
    """FinBERT embedding + sentiment extractor with on-disk cache."""

    def __init__(
        self,
        cache_dir: Path = Path("data/cache/finbert"),
        model_name: str = "ProsusAI/finbert",
        batch_size: int = 32,
        max_length: int = 256,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer = None
        self._encoder_model = None
        self._classifier_model = None
        self._device = None

    def _lazy_load(self) -> None:
        if self._tokenizer is not None:
            return

        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._encoder_model = AutoModel.from_pretrained(self.model_name).to(self._device)
        self._classifier_model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self._device)
        self._encoder_model.eval()
        self._classifier_model.eval()

    @staticmethod
    def _cache_key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _embed_misses(self, texts: list[str]) -> np.ndarray:
        self._lazy_load()
        import torch

        assert self._tokenizer is not None
        assert self._encoder_model is not None
        assert self._device is not None

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                toks = self._tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self._device) for k, v in toks.items()}
                outputs = self._encoder_model(**toks)
                cls = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float32)
                chunks.append(cls)
        return np.vstack(chunks) if chunks else np.zeros((0, 768), dtype=np.float32)

    def _sentiment_misses(self, texts: list[str]) -> np.ndarray:
        self._lazy_load()
        import torch

        assert self._tokenizer is not None
        assert self._classifier_model is not None
        assert self._device is not None

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                toks = self._tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self._device) for k, v in toks.items()}
                logits = self._classifier_model(**toks).logits
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
                chunks.append(probs)
        return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)

    def _load_or_compute(
        self,
        texts: list[str],
        cache_prefix: str,
        compute_fn,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        out: list[np.ndarray | None] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_texts: list[str] = []

        for i, text in enumerate(texts):
            key = self._cache_key(text)
            cache_file = self.cache_dir / f"{cache_prefix}_{key}.npy"
            if cache_file.exists():
                out[i] = np.load(cache_file)
            else:
                miss_indices.append(i)
                miss_texts.append(text)

        if miss_texts:
            computed = compute_fn(miss_texts)
            for pos, idx in enumerate(miss_indices):
                value = computed[pos]
                out[idx] = value
                key = self._cache_key(texts[idx])
                np.save(self.cache_dir / f"{cache_prefix}_{key}.npy", value)

        stacked = np.vstack([v for v in out if v is not None]).astype(np.float32)
        return stacked

    def encode_texts(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        return self._load_or_compute(texts, cache_prefix, self._embed_misses)

    def sentiment_probabilities(self, texts: list[str], cache_prefix: str) -> np.ndarray:
        return self._load_or_compute(texts, cache_prefix, self._sentiment_misses)


@dataclass(slots=True)
class FeatureBuildResult:
    training_table: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]
    embedding_features: list[str]


def _first_or_empty(value: object) -> str:
    if isinstance(value, list) and value:
        return str(value[0])
    if isinstance(value, str):
        return value
    return ""


def _session_label(minute_of_day: int) -> str:
    if minute_of_day < 570:
        return "premarket"
    if minute_of_day <= 960:
        return "regular"
    return "afterhours"


def _compute_similarity_to_previous(df: pd.DataFrame, emb_col: str, symbol_col: str) -> pd.Series:
    similarities = np.full(len(df), np.nan, dtype=np.float32)
    grouped = df.groupby(symbol_col, dropna=False)

    for _sym, idx in grouped.groups.items():
        indices = list(idx)
        for j in range(1, len(indices)):
            curr_idx = indices[j]
            prev_idx = indices[j - 1]
            curr = np.asarray(df.at[curr_idx, emb_col], dtype=np.float32)
            prev = np.asarray(df.at[prev_idx, emb_col], dtype=np.float32)
            denom = float(np.linalg.norm(curr) * np.linalg.norm(prev))
            similarities[curr_idx] = float(np.dot(curr, prev) / denom) if denom > 0 else np.nan

    return pd.Series(similarities, index=df.index, name="similarity_to_previous_news_same_symbol")


def build_finbert_catboost_training_table(
    benzinga_df: pd.DataFrame,
    newsquantified_df: pd.DataFrame,
    market_features_df: pd.DataFrame,
    embedding_backend: EmbeddingBackend | None = None,
) -> FeatureBuildResult:
    """Build a leakage-safe training table with text, metadata, and market-state features."""

    backend = embedding_backend or FinBertFeatureExtractor()

    news = benzinga_df.copy()
    news["timestamp"] = pd.to_datetime(news.get("created_at"), utc=True, errors="coerce")
    news["updated_at"] = pd.to_datetime(news.get("updated_at"), utc=True, errors="coerce")
    news["title"] = news.get("title", "").fillna("").astype(str)
    news["body"] = news.get("body", "").fillna("").astype(str)
    news["headline"] = news["title"]

    news["symbol"] = news.get("stock_symbols", pd.Series(index=news.index, dtype=object)).apply(_first_or_empty)
    news["exchange"] = news.get("stock_exchanges", pd.Series(index=news.index, dtype=object)).apply(_first_or_empty)
    news["channel"] = news.get("channel_names", pd.Series(index=news.index, dtype=object)).apply(_first_or_empty)
    news["author"] = news.get("author", "").fillna("").astype(str)

    news["number_of_symbols"] = news.get("stock_symbols", pd.Series(index=news.index, dtype=object)).apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    news["is_multi_ticker"] = (news["number_of_symbols"] > 1).astype(int)
    news["minute_of_day"] = news["timestamp"].dt.hour.fillna(0).astype(int) * 60 + news["timestamp"].dt.minute.fillna(0).astype(int)
    news["day_of_week"] = news["timestamp"].dt.dayofweek.fillna(-1).astype(int)
    news["session_label"] = news["minute_of_day"].apply(_session_label)

    news = news.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    news["time_since_last_news_same_symbol_minutes"] = (
        news.groupby("symbol")["timestamp"].diff().dt.total_seconds().div(60.0)
    )

    title_embeddings = backend.encode_texts(news["title"].tolist(), cache_prefix="title")
    title_body_texts = (news["title"] + " " + news["body"]).tolist()
    title_body_embeddings = backend.encode_texts(title_body_texts, cache_prefix="title_body")
    sentiment = backend.sentiment_probabilities(title_body_texts, cache_prefix="sentiment")

    news["title_embedding"] = [row.tolist() for row in title_embeddings]
    news["title_body_embedding"] = [row.tolist() for row in title_body_embeddings]
    news["sentiment_pos"] = sentiment[:, 0] if sentiment.shape[1] > 0 else np.nan
    news["sentiment_neu"] = sentiment[:, 1] if sentiment.shape[1] > 1 else np.nan
    news["sentiment_neg"] = sentiment[:, 2] if sentiment.shape[1] > 2 else np.nan

    news["similarity_to_previous_news_same_symbol"] = _compute_similarity_to_previous(
        news,
        emb_col="title_body_embedding",
        symbol_col="symbol",
    )

    title_lower = news["title"].str.lower()
    update_lag = (news["updated_at"] - news["timestamp"]).dt.total_seconds().fillna(0)
    news["is_material_update"] = (
        (update_lag > 120) | title_lower.str.contains("update") | title_lower.str.contains("correction")
    ).astype(int)

    nq = newsquantified_df.copy()
    if "publication_time" in nq.columns:
        nq["publication_time"] = pd.to_datetime(nq["publication_time"], utc=True, errors="coerce")
    # keep only non-leakage fields if present
    allowed_nq_cols = [c for c in ["symbol", "headline", "publication_time"] if c in nq.columns]
    if allowed_nq_cols:
        nq = nq[allowed_nq_cols].drop_duplicates()
        news = news.merge(nq, how="left", on=[c for c in ["symbol", "headline"] if c in nq.columns and c in news.columns])

    market = market_features_df.copy()
    market["timestamp"] = pd.to_datetime(market["timestamp"], utc=True, errors="coerce")
    market = market.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    news = news.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    merged = pd.merge_asof(
        news,
        market,
        by="symbol",
        left_on="timestamp",
        right_on="timestamp",
        direction="backward",
    )

    for col in REQUIRED_MARKET_FEATURES:
        if col not in merged.columns:
            merged[col] = np.nan

    numeric_features = [
        "number_of_symbols",
        "is_multi_ticker",
        "minute_of_day",
        "day_of_week",
        "time_since_last_news_same_symbol_minutes",
        "similarity_to_previous_news_same_symbol",
        "is_material_update",
        "sentiment_pos",
        "sentiment_neu",
        "sentiment_neg",
        *REQUIRED_MARKET_FEATURES,
    ]
    categorical_features = ["symbol", "exchange", "author", "channel", "session_label"]
    embedding_features = ["title_embedding", "title_body_embedding"]

    keep_cols = [
        "article_id",
        "timestamp",
        "title",
        "body",
        *categorical_features,
        *numeric_features,
        *embedding_features,
    ]
    keep_cols = [c for c in keep_cols if c in merged.columns]
    training_table = merged[keep_cols].copy()

    # enforce leakage protection by dropping known leakage and generic end-of-day columns
    leakage_like = [c for c in training_table.columns if c in LEAKAGE_COLUMNS or "end_of_day" in c.lower() or c.lower().endswith("_eod")]
    if leakage_like:
        training_table = training_table.drop(columns=leakage_like)

    return FeatureBuildResult(
        training_table=training_table,
        numeric_features=[c for c in numeric_features if c in training_table.columns],
        categorical_features=[c for c in categorical_features if c in training_table.columns],
        embedding_features=[c for c in embedding_features if c in training_table.columns],
    )


def write_training_artifacts(result: FeatureBuildResult, output_dir: Path) -> dict[str, Path]:
    """Persist training table and feature list files."""

    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "training_table.parquet"
    numeric_path = output_dir / "numeric_features.json"
    categorical_path = output_dir / "categorical_features.json"
    embedding_path = output_dir / "embedding_features.json"

    result.training_table.to_parquet(table_path, engine="pyarrow", index=False)
    numeric_path.write_text(json.dumps(result.numeric_features, indent=2))
    categorical_path.write_text(json.dumps(result.categorical_features, indent=2))
    embedding_path.write_text(json.dumps(result.embedding_features, indent=2))

    return {
        "training_table": table_path,
        "numeric_features": numeric_path,
        "categorical_features": categorical_path,
        "embedding_features": embedding_path,
    }
