"""General IO helper functions."""

from pathlib import Path


def ensure_dir(path: Path) -> Path:
    """Create directory if it does not exist and return it."""

    path.mkdir(parents=True, exist_ok=True)
    return path
