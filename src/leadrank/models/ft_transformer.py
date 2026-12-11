"""FT-Transformer (registry name `ft_transformer`), set up as in TabReD.

- Model: `rtdl_revisiting_models.FTTransformer`. Every feature becomes one
  token: numeric and binary columns through per-feature linear embeddings,
  categorical columns through embeddings (one extra row for categories never
  seen in training), plus a [CLS] token whose final state is the prediction.
- Preprocessing: `_tabular.TabularEncoder`, as for the MLP.
- Search space, from TabReD's paper/exp/ft_transformer/homesite-insurance/tuning.toml:
  - 1 to 4 blocks of width 32 to 256 (powers of two)
  - 8 attention heads, a ReLU feed-forward layer twice the block width, no
    residual dropout
  - attention dropout and feed-forward dropout each uniform on [0, 0.5]
  - AdamW, learning rate log-uniform on [1e-5, 1e-3], weight decay
    log-uniform on [1e-6, 1e-3], none on embeddings, norms and biases
- Training: batch size 1024 (the same small-subset rule as the MLP), early
  stopping on validation ROC AUC with a patience of 16 epochs, the best epoch
  kept, and no cap on epochs unless `max_epochs` is set. Optuna's TPE sampler,
  seeded (TabReD ran 25 trials).
- `params` in the config skips the search and trains that one configuration.
  The full-data replication uses this with TabReD's tuned Homesite configuration:
  TabReD's own run of it took 2.5 hours on a full 80 GB A100, so a search on
  full data doesn't fit our GPU slice.
- Under Slurm, training stops `deadline_margin_s` seconds before the job's time
  limit and keeps the best epoch so far (`_tabular.Deadline`).

Fitting a 10 GB GPU slice. Homesite has about 300 features, so about 300
tokens per row, and attention memory grows with the square of that.
- Attention runs through PyTorch's scaled_dot_product_attention, which gives
  the same result as rtdl's version without storing every token-by-token
  attention matrix.
- Training runs in bf16 autocast. Validation and test scoring run in full
  precision.
- If a batch still runs out of memory, it is split into smaller chunks whose
  gradients add up before one optimizer step, so the effective batch size
  stays as configured.
"""
from __future__ import annotations

import itertools
import math
import time
import types

import numpy as np
import optuna
import torch
import torch.nn.functional as F
from rtdl_revisiting_models import FTTransformer, MultiheadAttention
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch import nn

from leadrank.models._tabular import Deadline, TabularEncoder, batch_size_for, check_params, labels

DEFAULTS = {"n_trials": 10, "max_epochs": None, "patience": 16, "batch_size": 1024, "timeout_s": None,
            "params": None, "deadline_margin_s": 1800}
FIXED = {"attention_n_heads": 8, "ffn_d_hidden_multiplier": 2.0, "ffn_activation": "ReLU", "residual_dropout": 0.0}
PARAMS = {"n_blocks", "d_block", "attention_dropout", "ffn_dropout", "lr", "weight_decay"}


def suggest(trial: optuna.Trial) -> dict:
    return {
        "n_blocks": trial.suggest_int("n_blocks", 1, 4),
        "d_block": 2 ** trial.suggest_int("log2_d_block", 5, 8),
        "attention_dropout": trial.suggest_float("attention_dropout", 0.0, 0.5),
        "ffn_dropout": trial.suggest_float("ffn_dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }


def _sdpa_forward(self: MultiheadAttention, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
    """rtdl's MultiheadAttention.forward through scaled_dot_product_attention."""
    q, k, v = self.W_q(x_q), self.W_k(x_kv), self.W_v(x_kv)
    batch, n_q, d = q.shape
    heads = self._n_heads
    q, k, v = (z.reshape(batch, z.shape[1], heads, d // heads).transpose(1, 2) for z in (q, k, v))
    dropout = self.dropout.p if self.dropout is not None and self.training else 0.0
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
    x = x.transpose(1, 2).reshape(batch, n_q, d)
    return x if self.W_out is None else self.W_out(x)


def build(n_continuous: int, cardinalities: list[int], params: dict) -> FTTransformer:
    model = FTTransformer(
        n_cont_features=n_continuous,
        cat_cardinalities=[c + 1 for c in cardinalities],  # + the unseen-category code
        d_out=1,
        n_blocks=params["n_blocks"],
        d_block=params["d_block"],
        attention_dropout=params["attention_dropout"],
        ffn_dropout=params["ffn_dropout"],
        **FIXED,
    )
    for module in model.modules():
        if isinstance(module, MultiheadAttention):
            assert module.key_compression is None
            module.forward = types.MethodType(_sdpa_forward, module)
    return model


class Batcher:
    """Runs the model on row indices, halving the chunk size whenever the GPU runs out of memory."""

    def __init__(self, x_cont: torch.Tensor, x_cat: torch.Tensor | None):
        self.x_cont, self.x_cat = x_cont, x_cat
        self.train_chunk: int | None = None
        self.eval_chunk = 4096

    def forward(self, model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
        return model(self.x_cont[idx], None if self.x_cat is None else self.x_cat[idx]).squeeze(-1)

    def train_step(self, model, optimizer, loss_fn, y, idx, bf16: bool) -> None:
        while True:
            chunk = self.train_chunk or len(idx)
            try:
                optimizer.zero_grad(set_to_none=True)
                for part in idx.split(chunk):
                    with torch.autocast(idx.device.type, dtype=torch.bfloat16, enabled=bf16):
                        logits = self.forward(model, part)
                    (loss_fn(logits.float(), y[part]) * (len(part) / len(idx))).backward()
                optimizer.step()
                return
            except torch.OutOfMemoryError:
                if chunk == 1:
                    raise
                self.train_chunk = max(1, chunk // 2)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"    out of GPU memory: training in chunks of {self.train_chunk}", flush=True)

    @torch.inference_mode()
    def scores(self, model: nn.Module) -> np.ndarray:
        """Full-precision logits for every row."""
        model.eval()
        all_rows = torch.arange(len(self.x_cont), device=self.x_cont.device)
        while True:
            try:
                return torch.cat([self.forward(model, part) for part in all_rows.split(self.eval_chunk)]).cpu().numpy()
            except torch.OutOfMemoryError:
                if self.eval_chunk == 1:
                    raise
                self.eval_chunk //= 2
                torch.cuda.empty_cache()


def train_one(params, enc, train_b, val_b, y, y_val, *, seed, batch_size, max_epochs, patience, deadline=None):
    """Train one configuration.

    Returns (best state on CPU, best val AUC, epochs run, best epoch, whether the deadline cut it short).
    """
    device = train_b.x_cont.device
    torch.manual_seed(seed)
    model = build(enc.n_continuous, enc.cardinalities, params).to(device)
    optimizer = torch.optim.AdamW(model.make_parameter_groups(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator(device=device).manual_seed(seed)
    bf16 = device.type == "cuda"

    best_auc, best_state, best_epoch, epoch, cut = -math.inf, None, 0, 0, False
    start = time.perf_counter()
    for epoch in itertools.count(1) if max_epochs is None else range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), generator=generator, device=device).split(batch_size):
            train_b.train_step(model, optimizer, loss_fn, y, idx, bf16)
        val_scores = val_b.scores(model)
        if not np.isfinite(val_scores).all():  # diverged
            break
        auc = roc_auc_score(y_val, val_scores)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"    epoch {epoch}: val_auc={auc:.4f} best={best_auc:.4f}@{best_epoch} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
        if epoch - best_epoch >= patience:
            break
        if deadline is not None and deadline.passed():
            cut = True
            break
    return best_state, best_auc, epoch, best_epoch, cut


def fit(train, val, spec, seed, cfg):
    from leadrank.models import Fitted

    cfg = DEFAULTS | dict(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = TabularEncoder(spec, seed).fit(train)

    def batcher(df) -> Batcher:
        codes = enc.codes(df)
        return Batcher(torch.as_tensor(enc.continuous(df), device=device),
                       torch.as_tensor(codes, device=device) if codes.shape[1] else None)

    train_b, val_b = batcher(train), batcher(val)
    y, y_val = torch.as_tensor(labels(train), device=device), labels(val)
    batch_size = batch_size_for(len(train), int(cfg["batch_size"]))
    fixed = None if cfg["params"] is None else check_params(cfg["params"], PARAMS, "ft_transformer")
    n_trials = 1 if fixed else int(cfg["n_trials"])
    max_epochs = None if cfg["max_epochs"] is None else int(cfg["max_epochs"])
    deadline = Deadline(cfg["deadline_margin_s"])
    print(f"ft_transformer: {enc.n_continuous} continuous + {len(enc.cardinalities)} categorical tokens, "
          f"batch {batch_size}, device {device}, {'fixed configuration' if fixed else f'{n_trials} trials'}",
          flush=True)

    trials, best = [], {"auc": -math.inf}

    def objective(trial: optuna.Trial) -> float:
        params = fixed or suggest(trial)
        start = time.perf_counter()
        state, auc, epochs, best_epoch, cut = train_one(
            params, enc, train_b, val_b, y, y_val, seed=seed, batch_size=batch_size,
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
    timeout = cfg["timeout_s"]
    study.optimize(objective, n_trials=n_trials, timeout=None if timeout is None else float(timeout),
                   callbacks=[stop_at_deadline])
    if best.get("state") is None:
        raise RuntimeError("every FT-Transformer trial diverged")

    model = build(enc.n_continuous, enc.cardinalities, best["params"])
    model.load_state_dict(best["state"])
    model.to(device)

    def predict(df) -> np.ndarray:
        return expit(batcher(df).scores(model).astype(np.float64))

    return Fitted(
        name="ft_transformer",
        params=best["params"] | FIXED | {"batch_size": batch_size, "best_epoch": best["best_epoch"],
                                         "train_chunk": train_b.train_chunk, "fixed": fixed is not None},
        val_auc=float(best["auc"]),
        trials=trials,
        predict=predict,
    )
