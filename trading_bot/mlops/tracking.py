"""Optional MLflow tracking. If MLflow is not installed the run is skipped, never the training."""
from __future__ import annotations

import logging
from pathlib import Path

from trading_bot.mlops.registry import summarize
from trading_bot.model.train import TrainResult

log = logging.getLogger(__name__)


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def log_run(result: TrainResult, config: dict, model_dir: str | Path, experiment: str = "crypto-bot",
            tracking_uri: str | None = "sqlite:///mlflow.db") -> str | None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping experiment tracking")
        return None
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params({k: v for k, v in flatten(config).items() if v is not None})
        mlflow.log_metrics(summarize(result))
        for f in result.folds:
            mlflow.log_metrics({"fold_logloss": f.val_logloss, "fold_accuracy": f.val_accuracy,
                                "fold_brier_tp": f.val_p_tp_brier}, step=f.fold)
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        return run.info.run_id
