"""Typed data schemas for news and market records."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class NewsRecord:
    """Single normalized news item."""

    symbol: str
    headline: str
    published_at: datetime
    source: str


@dataclass(slots=True)
class MarketMoveLabel:
    """Supervised learning label for future price move."""

    symbol: str
    event_time: datetime
    target_return: float
    direction: int
