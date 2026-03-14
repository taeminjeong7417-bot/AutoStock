"""Data ingestion placeholders."""

from collections.abc import Sequence

import httpx
import pandas as pd

from news_alpha.config import AppSettings


async def fetch_news(settings: AppSettings) -> pd.DataFrame:
    """Fetch raw news from an HTTP endpoint and return a tabular representation."""

    headers = {"Authorization": f"Bearer {settings.news_api_key}"}
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(settings.news_api_base_url, headers=headers)
        response.raise_for_status()
        payload: Sequence[dict[str, object]] = response.json() if response.content else []

    return pd.DataFrame(payload)
