"""Model lifecycle: registry gate, prediction service, drift checks, experiment tracking."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from trading_bot.mlops import drift
from trading_bot.mlops.registry import Registry
from trading_bot.model.train import train_model
from trading_bot.serve import api

CFG = {"n_folds": 3, "embargo_bars": 2, "purge": True, "num_boost_round": 40, "early_stopping_rounds": 10,
       "params": {"objective": "multiclass", "num_class": 3, "learning_rate": 0.1, "num_leaves": 7,
                  "min_data_in_leaf": 20, "verbose": -1}}


def data(n=1500, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f0", "f1", "f2", "f3"])
    logits = np.c_[-signal * X.f0, signal * X.f0 + 0.5 * signal * X.f1, np.zeros(n)]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    return X, y, np.arange(n)


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    reg = Registry(tmp_path_factory.mktemp("reg"))
    X, y, idx = data(signal=1.5)
    v = reg.register(train_model(X, y, idx, CFG), CFG, tags={"data": "synthetic"})
    ok, why = reg.promote(v)
    assert ok, why
    return reg


def test_first_model_is_approved(registry):
    assert registry.index["approved"] == 1 and (registry.approved_dir / "meta.json").exists()


def test_worse_model_is_blocked_by_gate(registry):
    X, y, idx = data(signal=0.0, seed=1)          # no signal at all
    v = registry.register(train_model(X, y, idx, CFG), CFG)
    ok, why = registry.promote(v)
    assert not ok and "does not beat" in why and registry.index["approved"] == 1


def test_force_promote_is_recorded(tmp_path):
    reg = Registry(tmp_path)
    X, y, idx = data(signal=1.5)
    reg.promote(reg.register(train_model(X, y, idx, CFG), CFG))
    X2, y2, idx2 = data(signal=0.0, seed=3)
    ok, why = reg.promote(reg.register(train_model(X2, y2, idx2, CFG), CFG), force=True)
    assert ok and why.startswith("FORCED")


def test_prediction_service(registry):
    api.load(str(registry.root))
    c = TestClient(api.app)
    assert c.get("/health").json() == {"ok": True, "version": 1}
    rows = [{"f0": 2.0, "f1": 1.0, "f2": 0.0, "f3": 0.0}, {"f0": -2.0, "f1": -1.0, "f2": 0.0, "f3": 0.0}]
    r = c.post("/predict", json={"rows": rows})
    body = r.json()
    assert r.status_code == 200 and "X-Inference-ms" in r.headers
    assert body["p_tp"][0] > body["p_tp"][1]                       # the model learned the planted signal
    s = np.array(body["p_sl"]) + np.array(body["p_tp"]) + np.array(body["p_timeout"])
    assert np.all(s > 0)
    assert c.post("/predict", json={"rows": [{"f0": 1.0}]}).status_code == 422


def test_psi_flags_a_shifted_feature():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 5000), "b": rng.normal(0, 1, 5000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(1.0, 1, 2000)})
    rep = drift.feature_drift(ref, cur).set_index("feature")
    assert rep.loc["a", "status"] == "OK" and rep.loc["b", "status"] == "ALERT"


def test_ece_is_small_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p
    assert drift.expected_calibration_error(p, y) < 0.02
    assert drift.expected_calibration_error(np.clip(p + 0.3, 0, 1), y) > 0.15


def test_mlflow_tracking(tmp_path, registry, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    from trading_bot.mlops.tracking import log_run

    X, y, idx = data(signal=1.5, seed=5)
    res = train_model(X, y, idx, CFG)
    run_id = log_run(res, CFG, registry.root / "v1", tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")
    assert run_id
