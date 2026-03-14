"""Top-level CLI for news-alpha."""

import typer

from news_alpha.config import get_settings
from news_alpha.logging import configure_logging

app = typer.Typer(help="News-driven stock move prediction CLI.")


@app.callback()
def main() -> None:
    """Initialize application state for CLI commands."""

    settings = get_settings()
    configure_logging(settings.log_level)


@app.command("health")
def health() -> None:
    """Basic health command."""

    typer.echo("news-alpha is healthy")


@app.command("config")
def show_config() -> None:
    """Print effective configuration summary."""

    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2))
