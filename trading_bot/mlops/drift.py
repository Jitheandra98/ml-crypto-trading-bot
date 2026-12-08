"""Drift checks for a live model: feature drift (PSI) and calibration drift (expected calibration error)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. < 0.1 stable, 0.1–0.25 watch, > 0.25 the feature has moved."""
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) < bins or len(cur) < bins:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, warn: float = 0.1, alert: float = 0.25) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        if col in current.columns:
            v = psi(reference[col].to_numpy(float), current[col].to_numpy(float))
            rows.append({"feature": col, "psi": v,
                         "status": "ALERT" if v > alert else "WATCH" if v > warn else "OK"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def expected_calibration_error(p: np.ndarray, outcome: np.ndarray, bins: int = 10) -> float:
    """Average gap between predicted probability and observed frequency, weighted by bin size."""
    p, outcome = np.asarray(p, float), np.asarray(outcome, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - outcome[m].mean())
    return float(ece)
