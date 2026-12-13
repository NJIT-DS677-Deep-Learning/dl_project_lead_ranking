"""leadrank.claim_check: the weighted metrics match metrics.py exactly, and the pass rule behaves."""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from leadrank import claim_check as cc
from leadrank.metrics import top_k_capture


def labels_and_scores(n=2000, seed=0, coarse=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.19).astype(float)
    s = rng.normal(size=n) + 1.2 * y
    if coarse:  # many ties, like a small XGBoost ensemble
        s = np.round(s, 1)
    return y, s


@pytest.mark.parametrize("coarse", [False, True])
def test_unit_weights_match_metrics(coarse):
    y, s = labels_and_scores(coarse=coarse)
    r, ones = cc.Ranked.of(s), np.ones(len(y))
    assert cc.capture_w(r, ones, y) == pytest.approx(top_k_capture(y, s), abs=1e-12)
    assert cc.auc_w(r, ones, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


@pytest.mark.parametrize("coarse", [False, True])
def test_counts_match_an_explicit_resample(coarse):
    """Weights = how often each quote was drawn gives the same numbers as the resampled arrays."""
    y, s = labels_and_scores(coarse=coarse)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(y), len(y))
    w = np.bincount(idx, minlength=len(y)).astype(float)
    r = cc.Ranked.of(s)
    assert cc.capture_w(r, w, y) == pytest.approx(top_k_capture(y[idx], s[idx]), abs=1e-12)
    assert cc.auc_w(r, w, y) == pytest.approx(roc_auc_score(y[idx], s[idx]), abs=1e-12)


def fake_results(root, y, better: float, seeds=range(4)):
    """TabPFN scores carry `better` extra signal over both XGBoost versions."""
    rng = np.random.default_rng(0)
    for model in ("tabpfn", "xgboost_cv", "xgboost"):
        for size in (500, 2000):
            for seed in seeds:
                s = rng.normal(size=len(y)) + (1.0 + (better if model == "tabpfn" else 0.0)) * y
                out = root / model / f"n{size}_s{seed}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out.with_suffix(".scores.npy"), s.astype(np.float32))
                out.write_text(json.dumps({"model": model, "n_train": size, "seed": seed}))


def test_pass_rule(tmp_path):
    y, _ = labels_and_scores(n=3000)
    fake_results(tmp_path / "strong", y, better=1.0)
    fake_results(tmp_path / "equal", y, better=0.0)
    strong = cc.compare(cc.load_scores(tmp_path / "strong", len(y)), y, 500, "xgboost_cv", n_boot=200)
    equal = cc.compare(cc.load_scores(tmp_path / "equal", len(y)), y, 500, "xgboost_cv", n_boot=200)
    assert strong["holds"] and strong["capture"]["ci"][0] > 0 and strong["capture"]["ahead"] == 4
    assert not equal["holds"]
    assert strong["seeds"] == [0, 1, 2, 3]
    assert "claim holds" in cc.table([strong]) and "claim does not hold" in cc.table([equal])


def test_scores_must_match_the_test_set(tmp_path):
    y, _ = labels_and_scores(n=500)
    fake_results(tmp_path, y, better=0.0, seeds=[0])
    with pytest.raises(ValueError, match="scores for"):
        cc.load_scores(tmp_path, len(y) + 1)
