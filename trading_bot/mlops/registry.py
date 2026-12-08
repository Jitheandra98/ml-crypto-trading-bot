"""File-based model registry.

Every trained model becomes a numbered version with its metrics. A version is only promoted to "approved"
(the one the live bot and the API load) if it beats the current approved model on the validation folds.
The rule is code, not a judgement call, so a worse model cannot reach production by accident.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from trading_bot.model.train import TrainResult, save_model


def summarize(result: TrainResult) -> dict:
    f = result.folds
    return {
        "mean_val_logloss": float(np.mean([x.val_logloss for x in f])),
        "mean_val_accuracy": float(np.mean([x.val_accuracy for x in f])),
        "mean_val_brier_tp": float(np.mean([x.val_p_tp_brier for x in f])),
        "n_folds": len(f),
        "n_features": len(result.feature_columns),
    }


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_file = self.root / "registry.json"
        self.index = json.loads(self.index_file.read_text()) if self.index_file.exists() else {"versions": [], "approved": None}

    def _save(self) -> None:
        self.index_file.write_text(json.dumps(self.index, indent=2))

    def register(self, result: TrainResult, config: dict, tags: dict | None = None) -> int:
        v = len(self.index["versions"]) + 1
        d = self.root / f"v{v}"
        save_model(result, d)
        meta = {"version": v, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "metrics": summarize(result),
                "folds": [asdict(x) for x in result.folds], "config": config, "tags": tags or {}, "stage": "candidate"}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        self.index["versions"].append({"version": v, "metrics": meta["metrics"], "stage": "candidate"})
        self._save()
        return v

    def gate(self, v: int, min_logloss_gain: float = 0.002) -> tuple[bool, str]:
        cand = self.get(v)["metrics"]
        if self.index["approved"] is None:
            return True, "no approved model yet"
        cur = self.get(self.index["approved"])["metrics"]
        gain = cur["mean_val_logloss"] - cand["mean_val_logloss"]
        if gain < min_logloss_gain:
            return False, f"log loss {cand['mean_val_logloss']:.4f} does not beat approved v{self.index['approved']} ({cur['mean_val_logloss']:.4f}) by {min_logloss_gain}"
        if cand["mean_val_brier_tp"] > cur["mean_val_brier_tp"] + 0.002:
            return False, "calibration (Brier on P(TP)) got worse"
        return True, f"log loss improved by {gain:.4f}"

    def promote(self, v: int, force: bool = False) -> tuple[bool, str]:
        ok, why = self.gate(v)
        if not ok and not force:
            return False, why
        for e in self.index["versions"]:
            if e["stage"] == "approved":
                e["stage"] = "archived"
            if e["version"] == v:
                e["stage"] = "approved"
        self.index["approved"] = v
        self._save()
        shutil.copytree(self.root / f"v{v}", self.root / "approved", dirs_exist_ok=True)
        return True, why if ok else f"FORCED: {why}"

    def get(self, v: int) -> dict:
        return json.loads((self.root / f"v{v}" / "meta.json").read_text())

    @property
    def approved_dir(self) -> Path | None:
        return self.root / "approved" if self.index["approved"] else None
