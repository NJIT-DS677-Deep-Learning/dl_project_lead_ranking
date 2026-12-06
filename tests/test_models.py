"""Logistic regression and the MLP on a small synthetic table shaped like Homesite.

Needs the Fitted class from leadrank.models; skipped until it exists.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

if not hasattr(pytest.importorskip("leadrank.models"), "Fitted"):
    pytest.skip("leadrank.models.Fitted is not merged yet", allow_module_level=True)
from leadrank.models import logreg, mlp  # noqa: E402
from leadrank.models._tabular import TARGET, TabularEncoder  # noqa: E402


@dataclass
class Spec:
    numeric: list
    binary: list
    categorical: list


SPEC = Spec(["num_a", "num_b", "all_missing"], ["flag"], ["region", "code"])


def table(n, seed):
    """Conversion depends on num_a, flag and region; num_b is noise. Has gaps and rare codes."""
    rng = np.random.default_rng(seed)
    region = rng.choice(["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1])
    num_a = rng.normal(size=n)
    flag = rng.integers(0, 2, n)
    logit = 1.5 * num_a + 1.0 * flag + np.where(region == "west", 1.5, 0.0) - 2.0
    df = pd.DataFrame({
        "num_a": num_a,
        "num_b": rng.exponential(size=n),
        "all_missing": np.nan,
        "flag": flag,
        "region": region,
        "code": rng.integers(0, 5, n).astype(float),
        TARGET: (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
    })
    df.loc[rng.random(n) < 0.1, "num_a"] = np.nan
    df.loc[rng.random(n) < 0.1, "code"] = np.nan
    return df


def test_encoder_handles_missing_and_unseen_categories():
    train, test = table(300, 0), table(50, 1)
    test.loc[:4, "region"] = "unseen"
    enc = TabularEncoder(SPEC, seed=0).fit(train)
    cont, hot = enc.continuous(test), enc.one_hot(test)
    assert cont.shape == (50, 4) and np.isfinite(cont).all()
    assert enc.cardinalities[0] == 4 and enc.codes(test)[:5, 0].tolist() == [4] * 5
    assert hot.shape == (50, sum(enc.cardinalities))
    assert hot[:5, :4].sum() == 0  # unseen region: all zeros
    assert np.allclose(hot[5:].reshape(45, -1)[:, :4].sum(axis=1), 1)


@pytest.mark.parametrize("module, cfg", [
    (logreg, {"n_trials": 3}),
    (mlp, {"n_trials": 2, "max_epochs": 15, "patience": 4}),
])
def test_model_fits_and_scores(module, cfg):
    train, val, test = table(1500, 0), table(500, 1), table(500, 2)
    fitted = module.fit(train, val, SPEC, 0, cfg)
    prob = fitted.predict(test)
    assert prob.shape == (500,) and np.all((prob >= 0) & (prob <= 1))
    assert len(fitted.trials) == cfg["n_trials"]
    assert fitted.val_auc > 0.7, fitted.val_auc


def test_mlp_batch_size_keeps_16_steps_per_epoch():
    assert mlp.batch_size_for(500, 1024) == 32
    assert mlp.batch_size_for(2000, 1024) == 125
    assert mlp.batch_size_for(224_320, 1024) == 1024
