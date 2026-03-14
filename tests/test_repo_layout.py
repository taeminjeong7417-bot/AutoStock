from pathlib import Path


def test_required_layout_exists() -> None:
    required_paths = [
        Path("src/news_alpha"),
        Path("src/news_alpha/data"),
        Path("src/news_alpha/features"),
        Path("src/news_alpha/models"),
        Path("src/news_alpha/live"),
        Path("src/news_alpha/utils"),
        Path("tests"),
        Path("configs"),
        Path("scripts"),
    ]
    for path in required_paths:
        assert path.exists(), f"Missing expected path: {path}"
