"""XGBoost, TabPFN and the transductive transformer on a small synthetic table shaped like the prepared data.

TabPFN runs only where its weights are already downloaded (TABPFN_MODEL_CACHE_DIR set, as on Wulver).
"""
import os

import numpy as np
import pandas as pd
import pytest

from leadrank.data import LABEL, SPLIT, FeatureSpec
from leadrank.models import REGISTRY, Fitted

SPEC = FeatureSpec(numeric=["num_a", "num_b", "gappy"], binary=["flag"], categorical=["region", "code"])


def table(n: int, seed: int, split: str) -> pd.DataFrame:
    """Conversion depends on num_a, flag and region; num_b is noise. Categorical codes are float, NaN = missing."""
    rng = np.random.default_rng(seed)
    region = rng.choice([0.0, 1.0, 2.0, 3.0], n, p=[0.4, 0.3, 0.2, 0.1])
    num_a, flag = rng.normal(size=n), rng.integers(0, 2, n).astype(np.float32)
    logit = 1.5 * num_a + 1.0 * flag + np.where(region == 3.0, 1.5, 0.0) - 1.5
    df = pd.DataFrame({
        "num_a": num_a.astype(np.float32),
        "num_b": rng.exponential(size=n).astype(np.float32),
        "gappy": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)).astype(np.float32),
        "flag": flag,
        "region": region.astype(np.float32),
        "code": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 5, n)).astype(np.float32),
        LABEL: (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8),
        SPLIT: split,
    })
    return df


TRAIN, VAL, TEST = table(600, 0, "train"), table(400, 1, "val"), table(300, 2, "test")
TEST.loc[:9, "code"] = 7.0  # a code never seen in training or validation


def check(fitted: Fitted, name: str):
    assert fitted.name == name
    assert 0.6 < fitted.val_auc <= 1.0
    p = np.asarray(fitted.predict(TEST))
    assert p.shape == (len(TEST),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_registry_slots_are_lazy():
    assert all(callable(REGISTRY[m]) for m in ("xgboost", "tabpfn", "transductive"))


def test_xgboost():
    pytest.importorskip("xgboost")
    fitted = REGISTRY["xgboost"](TRAIN, VAL, SPEC, 0, {"n_trials": 2, "max_trees": 200, "early_stopping": 20})
    check(fitted, "xgboost")
    assert len(fitted.trials) == 2 and "best_iteration" in fitted.params


def test_transductive():
    pytest.importorskip("torch")
    cfg = {"n_trials": 1, "max_epochs": 3, "context_draws": 2, "set_size": 32, "sets_per_step": 2}
    fitted = REGISTRY["transductive"](TRAIN, VAL, SPEC, 0, cfg)
    check(fitted, "transductive")


@pytest.mark.skipif(not os.environ.get("TABPFN_MODEL_CACHE_DIR"), reason="TabPFN weights not set up here")
def test_tabpfn():
    pytest.importorskip("tabpfn")
    check(REGISTRY["tabpfn"](TRAIN, VAL, SPEC, 0, {}), "tabpfn")


def test_xgboost_cv_never_reads_validation_labels():
    """xgboost_cv chooses by CV inside the training quotes: shuffling the val labels can't change it."""
    pytest.importorskip("xgboost")
    cfg = {"n_trials": 2, "folds": 3, "max_trees": 200, "early_stopping": 20}
    fitted = REGISTRY["xgboost_cv"](TRAIN, VAL, SPEC, 0, cfg)
    check(fitted, "xgboost_cv")
    assert len(fitted.trials) == 2 and len(fitted.trials[0]["fold_aucs"]) == 3
    assert {"cv_auc", "n_estimators", "folds"} <= set(fitted.params)
    shuffled = VAL.copy()
    shuffled[LABEL] = np.random.default_rng(9).permutation(shuffled[LABEL].to_numpy())
    again = REGISTRY["xgboost_cv"](TRAIN, shuffled, SPEC, 0, cfg)
    assert {k: again.params[k] for k in again.params} == fitted.params
    assert np.array_equal(again.predict(TEST), fitted.predict(TEST))
