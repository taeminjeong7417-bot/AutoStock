"""CLI for live/streaming workflows."""

import asyncio

import typer

from news_alpha.config import get_settings
from news_alpha.live.inference_service import LiveInferenceConfig, LiveInferenceService
from news_alpha.live.stream import stream_messages
from news_alpha.logging import configure_logging

app = typer.Typer(help="Live streaming utilities.")


@app.command("listen")
def listen(max_messages: int = 3) -> None:
    """Listen to the configured websocket stream."""

    settings = get_settings()
    configure_logging(settings.log_level)
    messages = asyncio.run(stream_messages(settings.websocket_url, max_messages=max_messages))
    for message in messages:
        typer.echo(message)


@app.command("infer")
def infer(
    token: str = typer.Option(..., "--token"),
    tickers: str = typer.Option("", "--tickers"),
    ws_url: str | None = typer.Option(None, "--ws-url"),
    classifier_path: str = typer.Option("artifacts/models/direction_classifier.cbm", "--classifier-path"),
    regressor_path: str = typer.Option("artifacts/models/magnitude_regressor.cbm", "--regressor-path"),
    feature_metadata_path: str = typer.Option("artifacts/models/feature_metadata.json", "--feature-metadata-path"),
    market_features_path: str = typer.Option("artifacts/features/market_state.parquet", "--market-features-path"),
    output_parquet: str = typer.Option("artifacts/live/predictions.parquet", "--output-parquet"),
) -> None:
    """Run live Benzinga inference service."""

    settings = get_settings()
    configure_logging(settings.log_level)
    cfg = LiveInferenceConfig(
        ws_url=ws_url or settings.websocket_url,
        token=token,
        ticker_filters=[s.strip() for s in tickers.split(",") if s.strip()],
        classifier_path=classifier_path,
        regressor_path=regressor_path,
        feature_metadata_path=feature_metadata_path,
        market_features_path=market_features_path,
        output_parquet=output_parquet,
    )
    service = LiveInferenceService(cfg)
    asyncio.run(service.run_forever())
