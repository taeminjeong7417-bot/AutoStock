"""Live inference service for Benzinga websocket news events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
import websockets
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from news_alpha.features.pipeline import FinBertFeatureExtractor, _session_label

app = typer.Typer(help="Run live Benzinga websocket inference service.")


@dataclass(slots=True)
class LiveInferenceConfig:
    ws_url: str
    token: str
    ticker_filters: list[str]
    classifier_path: str
    regressor_path: str
    feature_metadata_path: str
    market_features_path: str
    output_parquet: str = "artifacts/live/predictions.parquet"
    cache_size_per_symbol: int = 128
    reconnect_max_backoff_s: float = 30.0
    heartbeat_interval_s: float = 15.0


def _parse_event_time(raw: dict[str, Any]) -> pd.Timestamp:
    event_time = raw.get("created") or raw.get("created_at") or raw.get("updated") or raw.get("updated_at")
    ts = pd.to_datetime(event_time, utc=True, errors="coerce")
    if pd.isna(ts):
        ts = pd.Timestamp(datetime.now(UTC))
    return ts


def normalize_benzinga_event(raw: dict[str, Any]) -> pd.DataFrame:
    """Normalize Benzinga websocket article payload to a one-row frame."""

    stocks = raw.get("stocks") if isinstance(raw.get("stocks"), list) else []
    channels = raw.get("channels") if isinstance(raw.get("channels"), list) else []

    symbols: list[str] = []
    exchanges: list[str] = []
    for s in stocks:
        if isinstance(s, dict):
            symbol = s.get("name") or s.get("symbol")
            exchange = s.get("exchange")
            if symbol:
                symbols.append(str(symbol))
            if exchange:
                exchanges.append(str(exchange))

    channel_names: list[str] = []
    for c in channels:
        if isinstance(c, dict):
            name = c.get("name") or c.get("slug")
            if name:
                channel_names.append(str(name))

    ts = _parse_event_time(raw)
    row = {
        "article_id": str(raw.get("id", "")),
        "timestamp": ts,
        "updated_at": pd.to_datetime(raw.get("updated") or raw.get("updated_at"), utc=True, errors="coerce"),
        "title": str(raw.get("title", "")),
        "body": str(raw.get("body", "")),
        "author": str(raw.get("author", "")),
        "symbol": symbols[0] if symbols else "",
        "exchange": exchanges[0] if exchanges else "",
        "channel": channel_names[0] if channel_names else "",
        "stock_symbols": symbols,
    }
    return pd.DataFrame([row])


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


class LiveInferenceService:
    """End-to-end websocket consumer with model inference and sinks."""

    def __init__(self, config: LiveInferenceConfig) -> None:
        self.config = config
        self.embedding = FinBertFeatureExtractor()
        self.classifier = CatBoostClassifier()
        self.classifier.load_model(config.classifier_path)
        self.regressor = CatBoostRegressor()
        self.regressor.load_model(config.regressor_path)

        self.feature_metadata = json.loads(Path(config.feature_metadata_path).read_text(encoding="utf-8"))
        feat_meta = self.feature_metadata.get("features", {})
        self.numeric_features: list[str] = list(feat_meta.get("numeric_features", []))
        self.categorical_features: list[str] = list(feat_meta.get("categorical_features", []))
        self.embedding_features: list[str] = list(feat_meta.get("embedding_features", []))
        self.all_features: list[str] = list(feat_meta.get("all_features", []))

        self.market = pd.read_parquet(config.market_features_path)
        self.market["timestamp"] = pd.to_datetime(self.market["timestamp"], utc=True, errors="coerce")
        self.market = self.market.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

        self.article_seen: set[str] = set()
        self.recent_by_symbol: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=config.cache_size_per_symbol)
        )
        self._parquet_buffer: list[dict[str, Any]] = []

    def _latest_market_state(self, symbol: str, ts: pd.Timestamp) -> dict[str, Any]:
        if not symbol:
            return {}
        sdf = self.market[self.market["symbol"] == symbol]
        sdf = sdf[sdf["timestamp"] <= ts]
        if sdf.empty:
            return {}
        latest = sdf.iloc[-1]
        return {k: latest.get(k) for k in self.numeric_features if k in sdf.columns}

    def _build_live_feature_row(self, normalized: pd.DataFrame) -> pd.DataFrame:
        row = normalized.iloc[0].copy()
        ts = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")
        row["number_of_symbols"] = len(row.get("stock_symbols", []) if isinstance(row.get("stock_symbols"), list) else [])
        row["is_multi_ticker"] = int(row["number_of_symbols"] > 1)
        row["minute_of_day"] = int(ts.hour * 60 + ts.minute) if not pd.isna(ts) else 0
        row["day_of_week"] = int(ts.day_of_week) if not pd.isna(ts) else -1
        row["session_label"] = _session_label(int(row["minute_of_day"]))

        symbol = str(row.get("symbol", ""))
        recent = self.recent_by_symbol[symbol]
        if recent:
            prev = recent[-1]
            prev_ts = pd.to_datetime(prev.get("timestamp"), utc=True, errors="coerce")
            delta = (ts - prev_ts).total_seconds() / 60.0 if not pd.isna(prev_ts) else np.nan
            row["time_since_last_news_same_symbol_minutes"] = delta
            curr_emb = np.asarray(row.get("title_body_embedding", []), dtype=np.float32)
            prev_emb = np.asarray(prev.get("title_body_embedding", []), dtype=np.float32)
            row["similarity_to_previous_news_same_symbol"] = _safe_cosine(curr_emb, prev_emb)
        else:
            row["time_since_last_news_same_symbol_minutes"] = np.nan
            row["similarity_to_previous_news_same_symbol"] = np.nan

        title = str(row.get("title", "")).lower()
        update_lag = (
            (pd.to_datetime(row.get("updated_at"), utc=True, errors="coerce") - ts).total_seconds()
            if not pd.isna(ts)
            else 0.0
        )
        row["is_material_update"] = int(update_lag > 120 or "update" in title or "correction" in title)

        market_state = self._latest_market_state(symbol, ts)
        for key in self.numeric_features:
            if key.startswith("ret_") or key.endswith("_pre") or key in {
                "gap_open_pct",
                "relative_volume",
                "spread_bp",
                "distance_to_vwap",
                "spy_ret_1m_pre",
                "sector_ret_1m_pre",
            }:
                row[key] = market_state.get(key, np.nan)

        return pd.DataFrame([row])

    def _apply_finbert(self, frame: pd.DataFrame) -> pd.DataFrame:
        title = frame["title"].fillna("").astype(str).tolist()
        title_body = (frame["title"].fillna("").astype(str) + " " + frame["body"].fillna("").astype(str)).tolist()

        title_emb = self.embedding.encode_texts(title, cache_prefix="live_title")
        title_body_emb = self.embedding.encode_texts(title_body, cache_prefix="live_title_body")
        sent = self.embedding.sentiment_probabilities(title_body, cache_prefix="live_sentiment")

        frame = frame.copy()
        frame["title_embedding"] = [v.tolist() for v in title_emb]
        frame["title_body_embedding"] = [v.tolist() for v in title_body_emb]
        frame["sentiment_pos"] = sent[:, 0]
        frame["sentiment_neu"] = sent[:, 1]
        frame["sentiment_neg"] = sent[:, 2]
        return frame

    def _predict(self, feature_row: pd.DataFrame) -> dict[str, Any]:
        df = feature_row.copy()

        for col in self.all_features:
            if col not in df.columns:
                if col in self.embedding_features:
                    df[col] = [[0.0, 0.0]]
                elif col in self.categorical_features:
                    df[col] = ""
                else:
                    df[col] = np.nan

        ordered = df[self.all_features]
        cat_indices = [self.all_features.index(c) for c in self.categorical_features if c in self.all_features]
        emb_indices = [self.all_features.index(c) for c in self.embedding_features if c in self.all_features]
        pool = Pool(ordered, cat_features=cat_indices, embedding_features=emb_indices if emb_indices else None)

        probs = self.classifier.predict_proba(pool)[0]
        cls = str(self.classifier.predict(pool).reshape(-1)[0])
        magnitude = float(self.regressor.predict(pool).reshape(-1)[0])
        confidence = float(np.max(probs))

        labels = ["down", "flat", "up"]
        direction_probs = {labels[i]: float(probs[i]) for i in range(min(3, len(probs)))}

        result = {
            "event_time": pd.Timestamp(df.iloc[0]["timestamp"]).isoformat(),
            "article_id": str(df.iloc[0].get("article_id", "")),
            "symbol": str(df.iloc[0].get("symbol", "")),
            "title": str(df.iloc[0].get("title", "")),
            "direction_probs": direction_probs,
            "predicted_direction": cls,
            "predicted_signed_move_bp": magnitude,
            "confidence_score": confidence,
        }
        return result

    def _persist_prediction(self, record: dict[str, Any]) -> None:
        print(json.dumps(record, ensure_ascii=False))
        self._parquet_buffer.append(record)
        out_path = Path(self.config.output_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        buffer_df = pd.DataFrame(self._parquet_buffer)
        if out_path.exists():
            old = pd.read_parquet(out_path)
            all_df = pd.concat([old, buffer_df], ignore_index=True)
            all_df = all_df.drop_duplicates(subset=["event_time", "article_id", "symbol"], keep="last")
        else:
            all_df = buffer_df
        all_df.to_parquet(out_path, engine="pyarrow", index=False)
        self._parquet_buffer.clear()

    async def handle_event(self, event: dict[str, Any]) -> None:
        action = str(event.get("action", "")).lower()
        payload = event.get("data", event)
        if not isinstance(payload, dict):
            return

        article_id = str(payload.get("id", ""))
        if action == "deleted":
            if article_id:
                self.article_seen.discard(article_id)
            return

        if action == "updated":
            # updates refresh dedupe key but do not trigger inference
            if article_id:
                self.article_seen.add(article_id)
            return

        if action != "created":
            return

        if article_id and article_id in self.article_seen:
            return
        if article_id:
            self.article_seen.add(article_id)

        normalized = normalize_benzinga_event(payload)
        fe = self._apply_finbert(normalized)
        live_features = self._build_live_feature_row(fe)
        record = self._predict(live_features)
        self._persist_prediction(record)

        symbol = str(live_features.iloc[0].get("symbol", ""))
        self.recent_by_symbol[symbol].append(live_features.iloc[0].to_dict())

    async def _heartbeat(self, websocket: Any) -> None:
        while True:
            await asyncio.sleep(self.config.heartbeat_interval_s)
            pong = await websocket.ping()
            await asyncio.wait_for(pong, timeout=10.0)

    async def _subscribe(self, websocket: Any) -> None:
        message = {
            "action": "subscribe",
            "data": {
                "token": self.config.token,
                "tickers": self.config.ticker_filters,
            },
        }
        await websocket.send(json.dumps(message))

    async def run_forever(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self.config.ws_url, ping_interval=None) as ws:
                    backoff = 1.0
                    await self._subscribe(ws)
                    hb = asyncio.create_task(self._heartbeat(ws))
                    try:
                        async for raw in ws:
                            try:
                                event = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            await self.handle_event(event)
                    finally:
                        hb.cancel()
                        with contextlib.suppress(Exception):
                            await hb
            except Exception:
                await asyncio.sleep(backoff)
                backoff = min(self.config.reconnect_max_backoff_s, backoff * 2.0)


def _split_csv(values: str) -> list[str]:
    return [v.strip() for v in values.split(",") if v.strip()]


@app.command("run")
def run_service(
    ws_url: str = typer.Option("wss://api.benzinga.com/api/v3/news/advanced/ws", "--ws-url"),
    token: str = typer.Option(..., "--token"),
    tickers: str = typer.Option("", "--tickers", help="Comma-separated ticker filters."),
    classifier_path: str = typer.Option("artifacts/models/direction_classifier.cbm", "--classifier-path"),
    regressor_path: str = typer.Option("artifacts/models/magnitude_regressor.cbm", "--regressor-path"),
    feature_metadata_path: str = typer.Option("artifacts/models/feature_metadata.json", "--feature-metadata-path"),
    market_features_path: str = typer.Option("artifacts/features/market_state.parquet", "--market-features-path"),
    output_parquet: str = typer.Option("artifacts/live/predictions.parquet", "--output-parquet"),
) -> None:
    cfg = LiveInferenceConfig(
        ws_url=ws_url,
        token=token,
        ticker_filters=_split_csv(tickers),
        classifier_path=classifier_path,
        regressor_path=regressor_path,
        feature_metadata_path=feature_metadata_path,
        market_features_path=market_features_path,
        output_parquet=output_parquet,
    )
    service = LiveInferenceService(cfg)
    asyncio.run(service.run_forever())


if __name__ == "__main__":
    app()
