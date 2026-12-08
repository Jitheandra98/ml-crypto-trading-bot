"""Inference wrapper — loads model + calibrators, predicts P(SL), P(TP), P(timeout)."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from trading_bot.model.train import apply_calibrators


class Predictor:
    def __init__(self, model_dir: str | Path):
        p = Path(model_dir)
        if (p / "model.lgb").exists() and _HAS_LGB:
            self.model = lgb.Booster(model_file=str(p / "model.lgb"))
            self._is_lgb = True
        else:
            with open(p / "model.pkl", "rb") as f:
                self.model = pickle.load(f)
            self._is_lgb = False
        with open(p / "calibrators.pkl", "rb") as f:
            self.calibrators = pickle.load(f)
        with open(p / "feature_columns.json") as f:
            self.feature_columns = json.load(f)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated [P(SL), P(TP), P(timeout)] per row."""
        # Align columns + order
        X_aligned = X[self.feature_columns].values
        if self._is_lgb:
            probs = self.model.predict(X_aligned)
        else:
            probs = self.model.predict_proba(X_aligned)
        return apply_calibrators(probs, self.calibrators)
