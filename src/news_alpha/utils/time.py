"""Time helpers."""

from datetime import UTC, datetime


def utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp."""

    return datetime.now(UTC)
