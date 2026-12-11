"""Logistic regression and the MLP on a small synthetic table shaped like Homesite.

Needs the Fitted class from leadrank.models; skipped until it exists.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

if not hasattr(pytest.importorskip("leadrank.models"), "Fitted"):
    pytest.skip("leadrank.models.Fitted is not merged yet", allow_module_level=True)
from leadrank.models import ft_transformer, logreg, mlp  # noqa: E402
from leadrank.models._tabular import TARGET, TabularEncoder, batch_size_for  # noqa: E402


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
    (ft_transformer, {"n_trials": 2, "max_epochs": 8, "patience": 3}),
])
def test_model_fits_and_scores(module, cfg):
    train, val, test = table(1500, 0), table(500, 1), table(500, 2)
    fitted = module.fit(train, val, SPEC, 0, cfg)
    prob = fitted.predict(test)
    assert prob.shape == (500,) and np.all((prob >= 0) & (prob <= 1))
    assert len(fitted.trials) == cfg["n_trials"]
    assert fitted.val_auc > 0.7, fitted.val_auc


@pytest.mark.parametrize("module, params", [
    (mlp, {"n_blocks": 1, "d_block": 64, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-5}),
    (ft_transformer, {"n_blocks": 1, "d_block": 32, "attention_dropout": 0.1, "ffn_dropout": 0.1,
                      "lr": 1e-3, "weight_decay": 1e-5}),
])
def test_fixed_params_skip_the_search(module, params):
    fitted = module.fit(table(600, 0), table(300, 1), SPEC, 0,
                        {"n_trials": 5, "max_epochs": 4, "patience": 2, "params": params})
    assert len(fitted.trials) == 1 and fitted.params["fixed"]
    assert {k: fitted.params[k] for k in params} == params
    with pytest.raises(ValueError, match="params need exactly"):
        module.fit(table(600, 0), table(300, 1), SPEC, 0, {"params": params | {"typo": 1}})


@pytest.mark.parametrize("module", [mlp, ft_transformer])
def test_slurm_deadline_stops_training_and_keeps_the_result(module, monkeypatch):
    """A job past its deadline stops after one epoch of one trial, and still returns a model."""
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1")  # long past
    fitted = module.fit(table(600, 0), table(300, 1), SPEC, 0, {"n_trials": 3, "patience": 50})
    assert len(fitted.trials) == 1
    assert fitted.trials[0]["epochs"] == 1 and fitted.trials[0]["cut_short"]
    assert fitted.predict(table(100, 2)).shape == (100,)


def test_batch_size_keeps_16_steps_per_epoch():
    assert batch_size_for(500, 1024) == 32
    assert batch_size_for(2000, 1024) == 125
    assert batch_size_for(224_320, 1024) == 1024


def test_sdpa_attention_matches_rtdl():
    """The memory-saving attention gives the same outputs as rtdl's own."""
    import torch
    from rtdl_revisiting_models import MultiheadAttention

    params = {"n_blocks": 2, "d_block": 32, "attention_dropout": 0.0, "ffn_dropout": 0.0}
    torch.manual_seed(0)
    model = ft_transformer.build(n_continuous=5, cardinalities=[3, 4], params=params).eval()
    x_cont, x_cat = torch.randn(16, 5), torch.stack([torch.randint(0, 4, (16,)), torch.randint(0, 5, (16,))], 1)
    with torch.no_grad():
        ours = model(x_cont, x_cat)
        for m in model.modules():
            if isinstance(m, MultiheadAttention):
                del m.forward  # back to rtdl's class method
        theirs = model(x_cont, x_cat)
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()
