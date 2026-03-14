"""CatBoost training pipeline for direction classification and magnitude regression."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

app = typer.Typer(help="Train CatBoost models for direction + magnitude.")


@dataclass(slots=True)
class TrainConfig:
    data_path: str
    output_dir: str = "artifacts/models"
    timestamp_col: str = "timestamp"
    direction_target: str = "direction"
    magnitude_target: str = "signed_magnitude_1m_bp"
    numeric_features_path: str | None = None
    categorical_features_path: str | None = None
    embedding_features_path: str | None = None
    train_fraction: float = 0.7
    valid_fraction: float = 0.15
    confidence_bucket_size: float = 0.1
    classification_params: dict[str, Any] | None = None
    regression_params: dict[str, Any] | None = None
    enable_optuna: bool = False
    optuna_trials: int = 20
    random_seed: int = 42


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        parsed = yaml.safe_load(f)
    if not isinstance(parsed, dict):
        raise ValueError("Config file must parse to a mapping")
    return parsed


def _load_feature_list(path: str | None) -> list[str]:
    if path is None:
        return []
    p = Path(path)
    if not p.exists():
        return []
    return [str(x) for x in json.loads(p.read_text(encoding="utf-8"))]


def _time_split(df: pd.DataFrame, train_fraction: float, valid_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(math.floor(n * train_fraction))
    valid_end = int(math.floor(n * (train_fraction + valid_fraction)))
    train_df = df.iloc[:train_end].copy()
    valid_df = df.iloc[train_end:valid_end].copy()
    test_df = df.iloc[valid_end:].copy()
    return train_df, valid_df, test_df


def _build_pool(
    df: pd.DataFrame,
    features: list[str],
    label_col: str,
    categorical_features: list[str],
    embedding_features: list[str],
) -> Pool:
    cat_indices = [features.index(c) for c in categorical_features if c in features]
    emb_indices = [features.index(c) for c in embedding_features if c in features]

    return Pool(
        data=df[features],
        label=df[label_col],
        cat_features=cat_indices,
        embedding_features=emb_indices if emb_indices else None,
    )


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray, bucket_size: float) -> dict[str, Any]:
    labels = ["down", "flat", "up"]
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    max_conf = y_proba.max(axis=1)
    conf_bucket = (np.floor(max_conf / bucket_size) * bucket_size).clip(0.0, 1.0)
    cal_df = pd.DataFrame({"bucket": conf_bucket, "correct": (y_true.to_numpy() == y_pred).astype(int)})
    calibration = (
        cal_df.groupby("bucket", dropna=False)
        .agg(accuracy=("correct", "mean"), count=("correct", "size"))
        .reset_index()
        .sort_values("bucket")
    )

    return {
        "macro_f1": f1_macro,
        "balanced_accuracy": bal_acc,
        "confusion_matrix": cm,
        "calibration_by_confidence_bucket": calibration.to_dict(orient="records"),
    }


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"mae": mae, "rmse": rmse}


def _optional_optuna_classifier(
    train_pool: Pool,
    valid_pool: Pool,
    trials: int,
    seed: int,
) -> dict[str, Any] | None:
    try:
        import optuna
    except Exception:
        return None

    def objective(trial: Any) -> float:
        params = {
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1:average=Macro",
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "random_seed": seed,
            "verbose": False,
        }
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=50, use_best_model=True, verbose=False)
        preds = model.predict(valid_pool).reshape(-1)
        return float(f1_score(valid_pool.get_label(), preds, average="macro"))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=trials)
    return study.best_params


def _optional_optuna_regressor(
    train_pool: Pool,
    valid_pool: Pool,
    trials: int,
    seed: int,
) -> dict[str, Any] | None:
    try:
        import optuna
    except Exception:
        return None

    def objective(trial: Any) -> float:
        params = {
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "iterations": trial.suggest_int("iterations", 200, 1200),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "random_seed": seed,
            "verbose": False,
        }
        model = CatBoostRegressor(**params)
        model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=50, use_best_model=True, verbose=False)
        preds = model.predict(valid_pool)
        return -float(np.sqrt(mean_squared_error(valid_pool.get_label(), preds)))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=trials)
    return study.best_params


def train_models(config: TrainConfig) -> dict[str, Any]:
    df = pd.read_parquet(config.data_path)
    df[config.timestamp_col] = pd.to_datetime(df[config.timestamp_col], utc=True, errors="coerce")
    df = df.sort_values(config.timestamp_col).reset_index(drop=True)

    categorical_features = _load_feature_list(config.categorical_features_path)
    embedding_features = _load_feature_list(config.embedding_features_path)
    numeric_features = _load_feature_list(config.numeric_features_path)

    if not numeric_features:
        excluded = {config.direction_target, config.magnitude_target, config.timestamp_col}
        numeric_features = [
            c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded and c not in embedding_features
        ]

    features = [
        *[c for c in numeric_features if c in df.columns],
        *[c for c in categorical_features if c in df.columns],
        *[c for c in embedding_features if c in df.columns],
    ]
    features = list(dict.fromkeys(features))

    label_cols = [config.direction_target, config.magnitude_target]
    trainable = df.dropna(subset=[config.timestamp_col, *label_cols]).copy()

    train_df, valid_df, test_df = _time_split(trainable, config.train_fraction, config.valid_fraction)

    cls_train = _build_pool(train_df, features, config.direction_target, categorical_features, embedding_features)
    cls_valid = _build_pool(valid_df, features, config.direction_target, categorical_features, embedding_features)
    cls_test = _build_pool(test_df, features, config.direction_target, categorical_features, embedding_features)

    reg_train = _build_pool(train_df, features, config.magnitude_target, categorical_features, embedding_features)
    reg_valid = _build_pool(valid_df, features, config.magnitude_target, categorical_features, embedding_features)
    reg_test = _build_pool(test_df, features, config.magnitude_target, categorical_features, embedding_features)

    clf_params = {
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1:average=Macro",
        "iterations": 600,
        "learning_rate": 0.05,
        "depth": 6,
        "random_seed": config.random_seed,
        "verbose": False,
    }
    if config.classification_params:
        clf_params.update(config.classification_params)

    reg_params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "iterations": 800,
        "learning_rate": 0.05,
        "depth": 6,
        "random_seed": config.random_seed,
        "verbose": False,
    }
    if config.regression_params:
        reg_params.update(config.regression_params)

    optuna_payload: dict[str, Any] = {}
    if config.enable_optuna:
        best_cls = _optional_optuna_classifier(cls_train, cls_valid, config.optuna_trials, config.random_seed)
        if best_cls:
            clf_params.update(best_cls)
            optuna_payload["classifier"] = best_cls
        best_reg = _optional_optuna_regressor(reg_train, reg_valid, config.optuna_trials, config.random_seed)
        if best_reg:
            reg_params.update(best_reg)
            optuna_payload["regressor"] = best_reg

    classifier = CatBoostClassifier(**clf_params)
    classifier.fit(cls_train, eval_set=cls_valid, early_stopping_rounds=50, use_best_model=True, verbose=False)

    regressor = CatBoostRegressor(**reg_params)
    regressor.fit(reg_train, eval_set=reg_valid, early_stopping_rounds=50, use_best_model=True, verbose=False)

    y_cls_pred = classifier.predict(cls_test).reshape(-1)
    y_cls_proba = classifier.predict_proba(cls_test)
    cls_metrics = _classification_metrics(test_df[config.direction_target], y_cls_pred, y_cls_proba, config.confidence_bucket_size)

    y_reg_pred = regressor.predict(reg_test)
    reg_metrics = _regression_metrics(test_df[config.magnitude_target], y_reg_pred)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classifier.save_model(str(out_dir / "direction_classifier.cbm"))
    regressor.save_model(str(out_dir / "magnitude_regressor.cbm"))

    metadata = {
        "features": {
            "numeric_features": [c for c in numeric_features if c in features],
            "categorical_features": [c for c in categorical_features if c in features],
            "embedding_features": [c for c in embedding_features if c in features],
            "all_features": features,
        },
        "split_sizes": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "config": asdict(config),
    }
    (out_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics = {
        "classification": cls_metrics,
        "regression": reg_metrics,
    }
    if optuna_payload:
        metrics["optuna"] = optuna_payload
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {"output_dir": str(out_dir), "metrics": metrics, "metadata": metadata}


@app.command()
def main(config: str = typer.Option(..., "--config", help="Path to YAML training config.")) -> None:
    config_path = Path(config)
    cfg = TrainConfig(**_load_yaml(config_path))
    result = train_models(cfg)
    typer.echo(json.dumps({"output_dir": result["output_dir"]}, indent=2))


if __name__ == "__main__":
    app()
