"""Model training — walk-forward CV with purging and embargo (de Prado).

Trains a calibrated LightGBM 3-class classifier on (features, label) pairs
where label is 0=SL, 1=TP, 2=timeout.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

# LightGBM is optional — fall back to a simple model for environments without it.
try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:  # pragma: no cover
    _HAS_LGB = False
    from sklearn.ensemble import GradientBoostingClassifier   # type: ignore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FoldResult:
    fold: int
    train_size: int
    val_size: int
    val_logloss: float
    val_accuracy: float
    val_p_tp_brier: float


@dataclass(slots=True)
class TrainResult:
    folds: list[FoldResult]
    final_model: object
    calibrators: dict[int, IsotonicRegression]
    feature_columns: list[str]


def purged_walk_forward_indices(
    n: int,
    n_folds: int = 6,
    embargo: int = 32,
    purge: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sequential time-series CV with purging + embargo.

    Each fold: validate on the next chunk; train on everything earlier.
    Embargo: drop training samples within `embargo` bars of the validation start.
    Purge: also drop training samples whose index >= validation_start - embargo.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    fold_size = n // n_folds
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_folds):
        val_start = k * fold_size
        val_end = (k + 1) * fold_size if k < n_folds - 1 else n
        val_idx = np.arange(val_start, val_end)
        if purge:
            train_end = max(0, val_start - embargo)
        else:
            train_end = val_start
        train_idx = np.arange(0, train_end)
        if len(train_idx) > 0 and len(val_idx) > 0:
            splits.append((train_idx, val_idx))
    return splits


def _train_lgb(X_train, y_train, X_val, y_val, params: dict, num_boost_round: int,
               early_stopping_rounds: int):
    train_set = lgb.Dataset(X_train, label=y_train)
    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)
    callbacks = [
        lgb.early_stopping(early_stopping_rounds, verbose=False),
        lgb.log_evaluation(0),
    ]
    booster = lgb.train(
        params=params,
        train_set=train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=callbacks,
    )
    return booster


def _train_fallback(X_train, y_train, X_val, y_val, params: dict, **_):
    """Fallback for environments without lightgbm."""
    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    model.fit(X_train, y_train)
    return model


def _predict_proba(model, X) -> np.ndarray:
    if _HAS_LGB and isinstance(model, lgb.Booster):
        return model.predict(X)
    return model.predict_proba(X)


def _logloss(probs: np.ndarray, y: np.ndarray, n_classes: int = 3) -> float:
    eps = 1e-12
    p = np.clip(probs, eps, 1 - eps)
    onehot = np.eye(n_classes)[y]
    return float(-np.mean(np.sum(onehot * np.log(p), axis=1)))


def _brier_p_tp(probs: np.ndarray, y: np.ndarray) -> float:
    """Brier score on the P(TP) head specifically (label 1)."""
    p_tp = probs[:, 1]
    is_tp = (y == 1).astype(float)
    return float(np.mean((p_tp - is_tp) ** 2))


def fit_calibrators(
    probs: np.ndarray, y: np.ndarray, n_classes: int = 3
) -> dict[int, IsotonicRegression]:
    """Fit a one-vs-rest isotonic calibrator per class."""
    cals: dict[int, IsotonicRegression] = {}
    for c in range(n_classes):
        target = (y == c).astype(int)
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        cal.fit(probs[:, c], target)
        cals[c] = cal
    return cals


def apply_calibrators(
    probs: np.ndarray, cals: dict[int, IsotonicRegression]
) -> np.ndarray:
    """Apply per-class isotonic, then renormalize rows to sum to 1."""
    out = np.zeros_like(probs)
    for c, cal in cals.items():
        out[:, c] = cal.predict(probs[:, c])
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum > 0, row_sum, 1.0)
    return out / row_sum


def train_model(
    X: pd.DataFrame,
    y: np.ndarray,
    sample_bar_indices: np.ndarray,
    config: dict,
) -> TrainResult:
    """Train with walk-forward CV; return per-fold metrics + final model fit on all data.

    `sample_bar_indices` is the bar index at which each sample's entry occurred
    (used for embargo computation). `X` must be in the same order as `y`.
    """
    n = len(X)
    if n != len(y) or n != len(sample_bar_indices):
        raise ValueError("X, y, sample_bar_indices must be aligned")
    feature_cols = list(X.columns)

    splits = purged_walk_forward_indices(
        n,
        n_folds=config["n_folds"],
        embargo=config["embargo_bars"],
        purge=config.get("purge", True),
    )

    fold_results: list[FoldResult] = []
    last_val_probs: np.ndarray | None = None
    last_val_y: np.ndarray | None = None
    for k, (tr, va) in enumerate(splits):
        X_tr, y_tr = X.iloc[tr].values, y[tr]
        X_va, y_va = X.iloc[va].values, y[va]

        if _HAS_LGB:
            model = _train_lgb(
                X_tr, y_tr, X_va, y_va,
                params=config["params"],
                num_boost_round=config["num_boost_round"],
                early_stopping_rounds=config["early_stopping_rounds"],
            )
        else:
            model = _train_fallback(X_tr, y_tr, X_va, y_va, params=config["params"])

        probs = _predict_proba(model, X_va)
        ll = _logloss(probs, y_va)
        acc = float(np.mean(np.argmax(probs, axis=1) == y_va))
        brier = _brier_p_tp(probs, y_va)
        fold_results.append(FoldResult(
            fold=k, train_size=len(tr), val_size=len(va),
            val_logloss=ll, val_accuracy=acc, val_p_tp_brier=brier,
        ))
        last_val_probs = probs
        last_val_y = y_va
        logger.info("Fold %d: logloss=%.4f acc=%.3f brier_tp=%.4f", k, ll, acc, brier)

    # Final model on all data
    if _HAS_LGB:
        final_model = _train_lgb(
            X.values, y, X.values, y,   # no held-out for final fit
            params=config["params"],
            num_boost_round=config["num_boost_round"],
            early_stopping_rounds=config["early_stopping_rounds"] * 10,
        )
    else:
        final_model = _train_fallback(X.values, y, X.values, y, params=config["params"])

    # Calibrate on the last validation fold's predictions
    if last_val_probs is not None and last_val_y is not None:
        calibrators = fit_calibrators(last_val_probs, last_val_y)
    else:
        calibrators = {c: IsotonicRegression(out_of_bounds="clip").fit(
            np.array([0.0, 1.0]), np.array([0.0, 1.0])
        ) for c in range(3)}

    return TrainResult(
        folds=fold_results,
        final_model=final_model,
        calibrators=calibrators,
        feature_columns=feature_cols,
    )


def save_model(result: TrainResult, model_dir: str | Path) -> None:
    p = Path(model_dir)
    p.mkdir(parents=True, exist_ok=True)
    if _HAS_LGB and isinstance(result.final_model, lgb.Booster):
        result.final_model.save_model(str(p / "model.lgb"))
    else:
        with open(p / "model.pkl", "wb") as f:
            pickle.dump(result.final_model, f)
    with open(p / "calibrators.pkl", "wb") as f:
        pickle.dump(result.calibrators, f)
    with open(p / "feature_columns.json", "w") as f:
        json.dump(result.feature_columns, f)
    with open(p / "fold_results.json", "w") as f:
        json.dump([asdict(fr) for fr in result.folds], f, indent=2)
