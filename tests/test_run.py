"""The runner and the collector against stand-ins for leadrank.data and leadrank.models.

The stand-ins follow the contract in WORK_PLAN.md (section 2), so these tests
don't need the Kaggle data or any real model.
"""
import json
import sys
import types
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from leadrank import collect, run


@dataclass
class Spec:
    numeric: list
    binary: list
    categorical: list


def fake_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    return pd.DataFrame({
        "x": signal + rng.normal(scale=0.5, size=n),
        "flag": rng.integers(0, 2, n),
        "cat": rng.choice(["a", "b", "c"], n),
        run.TARGET: (signal > 0.9).astype(int),
        "split": np.repeat(["train", "val", "test"], [n - 200, 100, 100]),
    })


@pytest.fixture
def stand_ins(monkeypatch):
    """Fake leadrank.data and leadrank.models modules; returns the fit calls made."""
    calls = []

    def load(raw_path):
        return fake_frame(), Spec(["x"], ["flag"], ["cat"])

    def training_subset(df, size, seed):
        train = df[df["split"] == "train"]
        return train if size is None else train.sample(n=size, random_state=seed)

    def fit(train, val, spec, seed, cfg):
        calls.append({"n": len(train), "seed": seed, "cfg": cfg, "splits": set(train["split"])})
        return types.SimpleNamespace(
            name="fake", params={"alpha": np.float64(0.5)}, val_auc=np.float32(0.75),
            trials=[{"alpha": 0.5}, {"alpha": 1.0}],
            predict=lambda df: 1 / (1 + np.exp(-df["x"].to_numpy())),
        )

    monkeypatch.setitem(sys.modules, "leadrank.data", types.SimpleNamespace(load=load, training_subset=training_subset))
    monkeypatch.setitem(sys.modules, "leadrank.models", types.SimpleNamespace(REGISTRY={"logreg": fit, "mlp": None}))
    return calls


def test_run_writes_the_contract_json(stand_ins, tmp_path):
    out = tmp_path / "results" / "logreg" / "n200_s1.json"
    cfg = tmp_path / "config.yaml"
    cfg.write_text("sizes: [200]\nseeds: [1]\nmodels:\n  logreg: 7\n")
    run.main(["--model", "logreg", "--n-train", "200", "--seed", "1", "--out", str(out), "--config", str(cfg)])

    result = json.loads(out.read_text())
    assert stand_ins == [{"n": 200, "seed": 1, "cfg": {"n_trials": 7}, "splits": {"train"}}]
    assert result["model"] == "logreg" and result["n_train"] == 200 and result["seed"] == 1
    assert result["full"] is False and result["trials"] == 2 and result["params"] == {"alpha": 0.5}
    assert set(result["test"]) == {"capture", "capture_of_ceiling", "roc_auc", "log_loss"}
    assert 0.5 < result["test"]["roc_auc"] <= 1 and result["val_auc"] == 0.75
    for key in ("runtime_s", "slurm_job_id", "host", "git_commit"):
        assert key in result
    assert result["cfg"] == {"n_trials": 7}
    assert not list(out.parent.glob("*.tmp"))
    scores = np.load(out.with_suffix(".scores.npy"))  # per-quote test scores, test-row order
    assert scores.dtype == np.float32 and scores.shape == (100,)


def test_full_uses_the_whole_training_window(stand_ins, tmp_path):
    out = tmp_path / "logreg" / "full_s0.json"
    run.main(["--model", "logreg", "--n-train", "full", "--seed", "0", "--out", str(out),
              "--config", str(tmp_path / "absent.yaml")])
    result = json.loads(out.read_text())
    assert result["full"] is True and result["n_train"] == 400
    assert stand_ins[0]["cfg"] == {}


def test_full_block_applies_to_full_data_runs_only(stand_ins, tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("models:\n  logreg:\n    n_trials: 20\n    full:\n      params: {lr: 0.001}\n")
    for n_train in ("100", "full"):
        run.main(["--model", "logreg", "--n-train", n_train, "--seed", "0",
                  "--out", str(tmp_path / "logreg" / f"{n_train}.json"), "--config", str(cfg)])
    assert stand_ins[0]["cfg"] == {"n_trials": 20}
    assert stand_ins[1]["cfg"] == {"n_trials": 20, "params": {"lr": 0.001}}


def test_unregistered_model_stops_before_fitting(stand_ins, tmp_path):
    with pytest.raises(SystemExit, match="no fit function"):
        run.main(["--model", "mlp", "--n-train", "100", "--seed", "0", "--out", str(tmp_path / "x.json")])
    assert stand_ins == []


@pytest.mark.parametrize("bad", ["0", "-5", "abc"])
def test_bad_n_train_is_rejected(bad, tmp_path):
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "mlp", "--n-train", bad, "--seed", "0", "--out", "x.json"])


def test_collect_builds_summary_and_lists_missing_runs(stand_ins, tmp_path, capsys):
    results = tmp_path / "results"
    cfg = tmp_path / "config.yaml"
    cfg.write_text("sizes: [100, 200]\nseeds: [0, 1]\n")
    for n, seed in [(100, 0), (100, 1), (200, 0)]:
        run.main(["--model", "logreg", "--n-train", str(n), "--seed", str(seed),
                  "--out", str(results / "logreg" / f"n{n}_s{seed}.json"), "--config", str(cfg)])
    run.main(["--model", "logreg", "--n-train", "full", "--seed", "0",
              "--out", str(results / "logreg" / "full_s0.json"), "--config", str(cfg)])

    df = collect.main(["--results", str(results), "--config", str(cfg)])
    summary = pd.read_csv(results / "summary.csv")
    assert len(summary) == 4 and list(summary.columns) == collect.COLUMNS
    assert summary["full"].tolist() == [False, False, False, True]
    assert summary["n_train"].tolist() == [100, 100, 200, 400]
    assert "missing logreg: n200_s1" in capsys.readouterr().out
    assert len(df) == 4


def test_collect_rejects_a_misfiled_result(tmp_path):
    (tmp_path / "mlp").mkdir()
    (tmp_path / "mlp" / "n500_s0.json").write_text(json.dumps({"model": "xgboost", "test": {}}))
    with pytest.raises(ValueError, match="xgboost"):
        collect.load_results(tmp_path)
