"""MLP (registry name `mlp`), set up as in TabReD so the replication is fair.

- Preprocessing: `_tabular.TabularEncoder`, with the categories one-hot encoded.
- Search space, from TabReD's paper/exp/mlp/homesite-insurance/tuning.toml:
  - 1 to 4 blocks of width 128 to 2048 (powers of two)
  - dropout either 0 or uniform on [0, 0.75]
  - AdamW, with the learning rate log-uniform on [1e-5, 1e-3] and the weight
    decay log-uniform on [1e-6, 1e-3]; biases get no weight decay
- Training: batch size 1024, early stopping on validation ROC AUC with a
  patience of 16 epochs, and the best epoch kept. No cap on epochs unless
  `max_epochs` is set (TabReD's tuned Homesite MLP peaked at epoch 357).
- Search: Optuna's TPE sampler, seeded, for `n_trials` trials (TabReD ran 100), or
  until `timeout_s` seconds have passed, if set.
- `params` in the config skips the search and trains that one configuration.
  The full-data replication uses this with TabReD's tuned Homesite configuration.
- Under Slurm, training stops `deadline_margin_s` seconds before the job's time
  limit and keeps the best epoch so far (`_tabular.Deadline`).

One change for small subsets: the batch size is min(1024, n / 16) (at least
32), so every epoch takes at least about 16 optimizer steps. With batch 1024,
a 500-row subset would get one step per epoch, and early stopping would end
training after about 16 steps.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import optuna
import torch
from rtdl_revisiting_models import MLP
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch import nn

from leadrank.models._tabular import Deadline, TabularEncoder, batch_size_for, check_params, labels

DEFAULTS = {"n_trials": 20, "max_epochs": None, "patience": 16, "batch_size": 1024, "timeout_s": None,
            "params": None, "deadline_margin_s": 1800}
PARAMS = {"n_blocks", "d_block", "dropout", "lr", "weight_decay"}
EVAL_BATCH = 32768


def suggest(trial: optuna.Trial) -> dict:
    use_dropout = trial.suggest_categorical("use_dropout", [False, True])
    return {
        "n_blocks": trial.suggest_int("n_blocks", 1, 4),
        "d_block": 2 ** trial.suggest_int("log2_d_block", 7, 11),
        "dropout": trial.suggest_float("dropout", 0.0, 0.75) if use_dropout else 0.0,
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }


@torch.inference_mode()
def scores(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Logits for every row, in evaluation batches."""
    model.eval()
    return torch.cat([model(chunk).squeeze(-1) for chunk in x.split(EVAL_BATCH)]).float().cpu().numpy()


def train_one(params, x, y, x_val, y_val, *, seed, batch_size, max_epochs, patience, deadline=None):
    """Train one configuration.

    Returns (best state on CPU, best val AUC, epochs run, best epoch, whether the deadline cut it short).
    """
    torch.manual_seed(seed)
    model = MLP(d_in=x.shape[1], d_out=1, n_blocks=params["n_blocks"],
                d_block=params["d_block"], dropout=params["dropout"]).to(x.device)
    no_decay = [p for name, p in model.named_parameters() if name.endswith("bias")]
    decay = [p for name, p in model.named_parameters() if not name.endswith("bias")]
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
                                  lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator(device=x.device).manual_seed(seed)

    best_auc, best_state, best_epoch, epoch, cut = -math.inf, None, 0, 0, False
    for epoch in itertools.count(1) if max_epochs is None else range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(x), generator=generator, device=x.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(x[idx]).squeeze(-1), y[idx]).backward()
            optimizer.step()
        val_scores = scores(model, x_val)
        if not np.isfinite(val_scores).all():  # diverged
            break
        auc = roc_auc_score(y_val, val_scores)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
        if deadline is not None and deadline.passed():
            cut = True
            break
    return best_state, best_auc, epoch, best_epoch, cut


def fit(train, val, spec, seed, cfg):
    from leadrank.models import Fitted

    cfg = DEFAULTS | dict(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = TabularEncoder(spec, seed).fit(train)

    def features(df) -> torch.Tensor:
        return torch.as_tensor(np.concatenate([encoder.continuous(df), encoder.one_hot(df)], axis=1), device=device)

    x, x_val = features(train), features(val)
    y, y_val = torch.as_tensor(labels(train), device=device), labels(val)
    batch_size = batch_size_for(len(train), int(cfg["batch_size"]))
    fixed = None if cfg["params"] is None else check_params(cfg["params"], PARAMS, "mlp")
    n_trials = 1 if fixed else int(cfg["n_trials"])
    max_epochs = None if cfg["max_epochs"] is None else int(cfg["max_epochs"])
    deadline = Deadline(cfg["deadline_margin_s"])
    print(f"mlp: {x.shape[1]} input features, batch {batch_size}, device {device}, "
          f"{'fixed configuration' if fixed else f'{n_trials} trials'}", flush=True)

    trials, best = [], {"auc": -math.inf}

    def objective(trial: optuna.Trial) -> float:
        params = fixed or suggest(trial)
        start = time.perf_counter()
        state, auc, epochs, best_epoch, cut = train_one(
            params, x, y, x_val, y_val, seed=seed, batch_size=batch_size,
            max_epochs=max_epochs, patience=int(cfg["patience"]), deadline=deadline)
        trials.append(params | {"val_auc": auc, "epochs": epochs, "best_epoch": best_epoch, "cut_short": cut,
                                "seconds": round(time.perf_counter() - start, 1)})
        print(f"  trial {trial.number}: val_auc={auc:.4f} best_epoch={best_epoch}/{epochs} "
              f"({time.perf_counter() - start:.0f}s){' CUT SHORT by the job time limit' if cut else ''} {params}",
              flush=True)
        if auc > best["auc"]:
            best.update(auc=auc, params=params, state=state, best_epoch=best_epoch)
        return auc if math.isfinite(auc) else 0.0

    def stop_at_deadline(study: optuna.Study, _trial) -> None:
        if deadline.passed():
            study.stop()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    timeout = cfg["timeout_s"]  # stop starting new trials after this many seconds
    study.optimize(objective, n_trials=n_trials, timeout=None if timeout is None else float(timeout),
                   callbacks=[stop_at_deadline])
    if best.get("state") is None:
        raise RuntimeError("every MLP trial diverged")

    p = best["params"]
    model = MLP(d_in=x.shape[1], d_out=1, n_blocks=p["n_blocks"], d_block=p["d_block"], dropout=p["dropout"])
    model.load_state_dict(best["state"])
    model.to(device)

    def predict(df) -> np.ndarray:
        return expit(scores(model, features(df)).astype(np.float64))

    return Fitted(
        name="mlp",
        params=p | {"batch_size": batch_size, "best_epoch": best["best_epoch"], "fixed": fixed is not None},
        val_auc=float(best["auc"]),
        trials=trials,
        predict=predict,
    )
