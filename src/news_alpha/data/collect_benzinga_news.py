"""Historical Benzinga news downloader CLI.

Example:
    python -m news_alpha.data.collect_benzinga_news \
      --date-from 2024-01-01 \
      --date-to 2024-03-31 \
      --primary-tickers AAPL,MSFT,NVDA \
      --display-output full
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import typer

BENZINGA_BASE_URL = "https://api.benzinga.com"
BENZINGA_NEWS_PATH = "/api/v2/news"
OUTPUT_ROOT = Path("data/raw/benzinga_news")

app = typer.Typer(help="Download and normalize historical Benzinga news.")


@dataclass(slots=True)
class CollectConfig:
    """Runtime configuration for the collection task."""

    token: str
    date_from: str | None = None
    date_to: str | None = None
    published_since: str | None = None
    updated_since: str | None = None
    tickers: str | None = None
    primary_tickers: str | None = None
    channels: str | None = None
    page: int = 0
    page_size: int = 100
    display_output: str = "full"
    max_retries: int = 5
    timeout_seconds: float = 30.0
    sleep_seconds: float = 0.25


def _coerce_iso_date(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if not text:
        return ""
    if "T" in text:
        text = text.split("T", maxsplit=1)[0]
    return text


def _extract_names(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            if item.get("name"):
                out.append(str(item["name"]))
            elif item.get("slug"):
                out.append(str(item["slug"]))
            elif item.get("symbol"):
                out.append(str(item["symbol"]))
        elif item is not None:
            out.append(str(item))
    return out


def _normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    stocks = raw.get("stocks", [])
    stock_symbols: list[str] = []
    stock_exchanges: list[str] = []
    if isinstance(stocks, list):
        for stock in stocks:
            if isinstance(stock, dict):
                symbol = stock.get("name") or stock.get("symbol")
                exchange = stock.get("exchange")
                if symbol:
                    stock_symbols.append(str(symbol))
                if exchange:
                    stock_exchanges.append(str(exchange))

    return {
        "article_id": str(raw.get("id", "")),
        "created_at": raw.get("created") or raw.get("created_at"),
        "updated_at": raw.get("updated") or raw.get("updated_at"),
        "title": raw.get("title", ""),
        "teaser": raw.get("teaser", ""),
        "body": raw.get("body", ""),
        "author": raw.get("author", ""),
        "url": raw.get("url", ""),
        "channel_names": _extract_names(raw.get("channels")),
        "stock_symbols": stock_symbols,
        "stock_exchanges": stock_exchanges,
        "tags": _extract_names(raw.get("tags")),
        "raw_json": json.dumps(raw, ensure_ascii=False),
    }


def _extract_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("news", "data", "results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _request_with_retries(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    max_retries: int,
) -> httpx.Response:
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url, params=params)
            if response.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"retryable status {response.status_code}", request=response.request, response=response
                )
            response.raise_for_status()
            return response
        except (httpx.RequestError, httpx.HTTPStatusError):
            if attempt >= max_retries:
                raise
            sleep_for = min(30.0, 0.5 * math.pow(2, attempt))
            time.sleep(sleep_for)
    raise RuntimeError("unreachable")


def fetch_all_news(config: CollectConfig) -> list[dict[str, Any]]:
    """Fetch all pages from Benzinga news endpoint with retries and throttling."""

    params: dict[str, Any] = {
        "token": config.token,
        "dateFrom": config.date_from,
        "dateTo": config.date_to,
        "publishedSince": config.published_since,
        "updatedSince": config.updated_since,
        "tickers": config.tickers,
        "primaryTickers": config.primary_tickers,
        "channels": config.channels,
        "page": config.page,
        "pageSize": config.page_size,
        "displayOutput": config.display_output,
    }
    params = {k: v for k, v in params.items() if v is not None and v != ""}

    all_records: list[dict[str, Any]] = []
    current_page = int(params.get("page", 0))

    with httpx.Client(timeout=config.timeout_seconds, base_url=BENZINGA_BASE_URL) as client:
        while True:
            params["page"] = current_page
            response = _request_with_retries(
                client=client,
                url=BENZINGA_NEWS_PATH,
                params=params,
                max_retries=config.max_retries,
            )
            payload = response.json()
            records = _extract_records(payload)
            if not records:
                break

            all_records.extend(records)

            if len(records) < config.page_size:
                break

            current_page += 1
            time.sleep(config.sleep_seconds)

    return all_records


def normalize_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize Benzinga records into a flat tabular frame."""

    normalized = [_normalize_record(record) for record in records]
    frame = pd.DataFrame(normalized)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "article_id",
                "created_at",
                "updated_at",
                "title",
                "teaser",
                "body",
                "author",
                "url",
                "channel_names",
                "stock_symbols",
                "stock_exchanges",
                "tags",
                "raw_json",
            ]
        )
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    frame["updated_at"] = pd.to_datetime(frame["updated_at"], utc=True, errors="coerce")
    return frame


def write_partitioned_parquet(frame: pd.DataFrame, output_root: Path = OUTPUT_ROOT) -> list[Path]:
    """Write one parquet file per creation date partition."""

    if frame.empty:
        return []

    working = frame.copy()
    working["partition_date"] = working["created_at"].dt.date
    fallback = datetime.now(UTC).date()
    working["partition_date"] = working["partition_date"].fillna(fallback)

    outputs: list[Path] = []
    for partition_day, day_df in working.groupby("partition_date", dropna=False):
        day_str = _coerce_iso_date(partition_day)
        partition_dir = output_root / f"date={day_str}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        output_file = partition_dir / "news.parquet"
        day_df.drop(columns=["partition_date"]).to_parquet(output_file, engine="pyarrow", index=False)
        outputs.append(output_file)

    return outputs


@app.command()
def main(
    token: str = typer.Option(..., help="Benzinga API token."),
    date_from: str | None = typer.Option(None, "--date-from"),
    date_to: str | None = typer.Option(None, "--date-to"),
    published_since: str | None = typer.Option(None, "--published-since"),
    updated_since: str | None = typer.Option(None, "--updated-since"),
    tickers: str | None = typer.Option(None, "--tickers"),
    primary_tickers: str | None = typer.Option(None, "--primary-tickers"),
    channels: str | None = typer.Option(None, "--channels"),
    page: int = typer.Option(0, "--page"),
    page_size: int = typer.Option(100, "--page-size"),
    display_output: str = typer.Option("full", "--display-output"),
    max_retries: int = typer.Option(5, "--max-retries"),
    sleep_seconds: float = typer.Option(0.25, "--sleep-seconds"),
) -> None:
    """Collect historical Benzinga news and persist daily parquet partitions."""

    config = CollectConfig(
        token=token,
        date_from=date_from,
        date_to=date_to,
        published_since=published_since,
        updated_since=updated_since,
        tickers=tickers,
        primary_tickers=primary_tickers,
        channels=channels,
        page=page,
        page_size=page_size,
        display_output=display_output,
        max_retries=max_retries,
        sleep_seconds=sleep_seconds,
    )

    records = fetch_all_news(config)
    frame = normalize_to_frame(records)
    outputs = write_partitioned_parquet(frame)

    typer.echo(f"Downloaded records: {len(records)}")
    for output in outputs:
        typer.echo(str(output))


if __name__ == "__main__":
    app()
