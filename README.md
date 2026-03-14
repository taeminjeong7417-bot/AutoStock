# news-alpha

Production-style Python 3.11 skeleton for a **news-driven stock move prediction** system.

## Tech stack

- Package manager/runtime workflow: **uv**
- Configuration: **pydantic** + `.env`
- CLI: **typer**
- Logging: **structlog**
- Data/modeling libs: `pandas`, `numpy`, `scikit-learn`, `catboost`, `transformers`, `torch`, `websockets`, `httpx`, `pyarrow`

## Project structure

```text
.
├── configs/
├── data/
├── scripts/
├── src/
│   └── news_alpha/
│       ├── data/
│       ├── features/
│       ├── live/
│       ├── models/
│       └── utils/
├── tests/
├── .env.example
└── pyproject.toml
```

## Setup

1. Install Python 3.11 and [uv](https://github.com/astral-sh/uv).
2. Create a virtual environment and install dependencies:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra dev
```

3. Create your environment file:

```bash
cp .env.example .env
```

4. Run the CLI:

```bash
uv run news-alpha --help
uv run news-alpha-live --help
```

## Historical Benzinga downloader

Run the downloader module directly:

```bash
python -m news_alpha.data.collect_benzinga_news \
  --token "$BENZINGA_TOKEN" \
  --date-from 2024-01-01 \
  --date-to 2024-03-31 \
  --primary-tickers AAPL,MSFT,NVDA \
  --display-output full
```

Output is normalized and written as one parquet file per day under:

- `data/raw/benzinga_news/date=YYYY-MM-DD/news.parquet`


## NewsQuantified loader

Use `news_alpha.data.newsquantified_loader` to load historical files or API payloads, normalize schema, run validation checks, and persist parquet output.

- Normalized output path: `data/raw/newsquantified/newsquantified.parquet`
- Validation checks include:
  - missing symbol
  - missing publication time
  - duplicate rows by `(symbol, publication_time, headline)`
  - invalid numeric strings


## FinBERT + CatBoost feature pipeline

`news_alpha.features.pipeline` builds a single training table from:
- normalized Benzinga news
- normalized NewsQuantified data
- intraday market state parquet keyed by `(symbol, timestamp)`

It produces:
- `training_table.parquet`
- `numeric_features.json`
- `categorical_features.json`
- `embedding_features.json`

Text features are generated with `ProsusAI/finbert` (GPU when available, CPU fallback) and cached under `data/cache/finbert/`.


## Post-news label builder

`news_alpha.models.label_builder` creates leakage-safe training labels for post-news horizons:
- `direction` (1m): down / flat / up based on abnormal return thresholds (<= -15 bp, between, >= 15 bp)
- `signed_magnitude_1m_bp` clipped to `[-300, 300]`
- auxiliary labels: `direction_30s`, `direction_5m`

If abnormal returns are not directly present, it computes:
`abnormal_return = stock_return - benchmark_return`
with benchmark mode support for `SPY` or `sector` returns.


## Model training CLI

Train CatBoost direction (3-class) and magnitude (1m signed bp) models with time-based splits:

```bash
python -m news_alpha.models.train --config configs/train.yaml
```

Artifacts are exported under `artifacts/models/` including:
- `direction_classifier.cbm`
- `magnitude_regressor.cbm`
- `feature_metadata.json`
- `metrics.json`

Metrics include macro F1, balanced accuracy, confusion matrix, MAE, RMSE, and calibration by confidence bucket.


## Live Benzinga inference service

Run websocket-driven inference using trained CatBoost models:

```bash
python -m news_alpha.live.inference_service run   --token "$BENZINGA_TOKEN"   --tickers AAPL,MSFT,NVDA   --classifier-path artifacts/models/direction_classifier.cbm   --regressor-path artifacts/models/magnitude_regressor.cbm   --feature-metadata-path artifacts/models/feature_metadata.json   --market-features-path artifacts/features/market_state.parquet   --output-parquet artifacts/live/predictions.parquet
```

The service:
- subscribes to Benzinga websocket news (`created`, `updated`, `deleted` actions)
- deduplicates by article id and maintains recent per-symbol in-memory caches
- computes live FinBERT embeddings/sentiment and joins latest market state features
- emits JSON prediction records to stdout and persists parquet output
- uses heartbeat ping/pong and exponential-backoff reconnect


## End-to-end local demo

Run a small local demo with mock datasets (features -> labels -> optional training -> mocked live inference):

```bash
python scripts/run_local_demo.py
```

Outputs are written under `artifacts/demo/`.

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy src
```

## Notes

- This repository is intentionally scaffolded with placeholder modules and type hints.
- Replace placeholder implementations with production integrations and model logic.
