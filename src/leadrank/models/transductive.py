"""Transductive transformer (registry name `transductive`), adapted from Assignment 3.

Rows are scored in sets. Each set joins `set_size` labeled training rows with `set_size` unlabeled rows,
passes them through a fixed (non-learned) layer norm, one-head self-attention with no positional
encoding (row order means nothing), the same norm again, and a linear head. Labels are never an input:
the unlabeled rows shape each other's representation through attention only.

Training (Assignment 3, Q6-Q7): the labeled half covers the training rows once per epoch; the unlabeled
half is drawn from the validation months' features (never their labels). Loss is on the labeled half.
Scoring (Q8): each row to score sits in the unlabeled half of a set whose labeled half is a random draw
of training rows, averaged over `context_draws` draws. The test months are seen only at scoring time.

Two changes from the assignment, both reported in section B:
- a linear embedding from Homesite's inputs (several hundred after one-hot encoding) to width `d`;
- a residual connection around attention, so each row's own features reach the head directly.

Inputs: numeric columns median-filled and quantile-transformed to a normal shape (as TabReD does for
its networks), one 0/1 flag per distinct missing-value pattern, binary columns as is, categorical codes
one-hot with an extra code for missing or unseen.

Comparing it with TabPFN asks what pretraining adds on top of attention across rows (section E).

cfg keys (experiments/config.yaml, models.transductive): n_trials (8), max_epochs (100), patience (8),
min_steps_per_epoch (20), set_size (128), sets_per_step (4), context_draws (8), residual (true).
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from leadrank.data import LABEL

DEFAULTS = {
    "n_trials": 8,
    "max_epochs": 100,
    "patience": 8,  # epochs without a better validation AUC before stopping
    "min_steps_per_epoch": 20,  # small training sets still get 20 updates between validation checks
    "set_size": 128,  # Assignment 3: 128 labeled + 128 unlabeled rows per set
    "sets_per_step": 4,
    "context_draws": 8,  # scores averaged over 8 random training contexts (the assignment used 1)
    "residual": True,
}
MIN_MISSING_SHARE = 0.001


# ---------- inputs ----------

class Encoder:
    """Fitted on the training rows only."""

    def __init__(self, spec, frames: list[pd.DataFrame], seed: int) -> None:
        self.spec, self.seed = spec, seed
        # Highest code seen in training or validation; the next code means missing or unseen.
        self.missing_code = {
            c: int(max((df[c].max() for df in frames if df[c].notna().any()), default=-1)) + 1
            for c in spec.categorical
        }

    @property
    def cardinalities(self) -> list[int]:
        return [self.missing_code[c] + 1 for c in self.spec.categorical]

    @property
    def n_num(self) -> int:
        return len(self.spec.numeric) + len(self.flag_columns) + len(self.spec.binary)

    def fit(self, train: pd.DataFrame) -> Encoder:
        from sklearn.preprocessing import QuantileTransformer

        num = train[self.spec.numeric]
        missing = num.isna()
        frequent = missing.loc[:, missing.mean() >= MIN_MISSING_SHARE]
        self.flag_columns = list(frequent.T.drop_duplicates().index)  # one column per missing pattern
        self.medians = num.median().fillna(0.0)  # a column missing in the whole subset gets 0
        self.quantiles = QuantileTransformer(
            output_distribution="normal", n_quantiles=min(1000, len(train)), subsample=10**9,
            random_state=self.seed,
        ).fit(num.fillna(self.medians).to_numpy())
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        num = df[self.spec.numeric]
        scaled = self.quantiles.transform(num.fillna(self.medians).to_numpy()).astype(np.float32)
        flags = num[self.flag_columns].isna().to_numpy(dtype=np.float32)
        binary = df[self.spec.binary].fillna(0.0).to_numpy(dtype=np.float32)
        cat = np.zeros((len(df), len(self.spec.categorical)), dtype=np.int64)
        for i, c in enumerate(self.spec.categorical):
            codes = df[c].fillna(self.missing_code[c]).to_numpy()
            cat[:, i] = np.where(codes > self.missing_code[c], self.missing_code[c], codes)
        return np.hstack([scaled, flags, binary]), cat


# ---------- network and set construction (torch imported inside fit) ----------

def _build_classes():
    import torch
    import torch.nn as nn

    class OneHot(nn.Module):
        def __init__(self, cardinalities: list[int]) -> None:
            super().__init__()
            offsets = np.concatenate([[0], np.cumsum(cardinalities)[:-1]]).astype(np.int64)
            self.register_buffer("offsets", torch.as_tensor(offsets))
            self.width = int(sum(cardinalities))

        def forward(self, cat):
            flat = cat.reshape(-1, cat.shape[-1])
            out = torch.zeros(len(flat), self.width, device=cat.device)
            out.scatter_(1, flat + self.offsets, 1.0)
            return out.reshape(*cat.shape[:-1], self.width)

    def fixed_layer_norm(x, eps: float = 1e-8):
        """Assignment 3, Q3: each row divided by its L2 norm, no learned scale or shift."""
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    class TransductiveNet(nn.Module):
        def __init__(self, n_num: int, cards: list[int], d: int, dropout: float, residual: bool) -> None:
            super().__init__()
            self.onehot = OneHot(cards)
            self.embed = nn.Linear(n_num + self.onehot.width, d)
            self.attn = nn.MultiheadAttention(d, num_heads=1, dropout=dropout, batch_first=True)
            self.head = nn.Linear(d, 1)
            self.residual = residual

        def forward(self, num, cat):
            """num (sets, rows, n_num), cat (sets, rows, n_cat) -> one logit per row."""
            h = fixed_layer_norm(self.embed(torch.cat([num, self.onehot(cat)], dim=-1)))
            a, _ = self.attn(h, h, h, need_weights=False)
            return self.head(fixed_layer_norm(h + a if self.residual else a)).squeeze(-1)

    return TransductiveNet


class _Sets:
    """Builds training and scoring sets (Assignment 3, Q6-Q8)."""

    def __init__(self, torch, device, train_num, train_cat, pool_num, pool_cat, set_size, sets_per_step, seed):
        self.torch, self.device = torch, device
        self.train_num, self.train_cat = train_num, train_cat
        self.pool_num, self.pool_cat = pool_num, pool_cat
        self.k, self.s = set_size, sets_per_step
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _rand(self, high: int, shape: tuple[int, ...]):
        return self.torch.randint(0, high, shape, generator=self.gen).to(self.device)

    def train_logits(self, model, y, idx):
        torch, s, k = self.torch, self.s, self.k
        if len(idx) < s * k:  # last step of an epoch: pad with random training rows (Q6)
            idx = torch.cat([idx, self._rand(len(self.train_num), (s * k - len(idx),))])
        lab = idx.reshape(s, k)
        unl = self._rand(len(self.pool_num), (s, k))
        num = torch.cat([self.train_num[lab], self.pool_num[unl]], dim=1)
        cat = torch.cat([self.train_cat[lab], self.pool_cat[unl]], dim=1)
        return model(num, cat)[:, :k].reshape(-1), y[lab].reshape(-1)

    def predict(self, model, num_x, cat_x, draws: int):
        torch, k, n = self.torch, self.k, len(num_x)
        total = torch.zeros(n, device=self.device, dtype=torch.float64)
        count = torch.zeros(n, device=self.device, dtype=torch.float64)
        n_sets = math.ceil(n / k)
        with torch.no_grad():
            for _ in range(draws):
                order = torch.randperm(n, generator=self.gen).to(self.device)
                order = torch.cat([order, self._rand(n, (n_sets * k - n,))]).reshape(n_sets, k)
                context = self._rand(len(self.train_num), (n_sets, k))
                for start in range(0, n_sets, 64):
                    tgt, ctx = order[start:start + 64], context[start:start + 64]
                    num = torch.cat([self.train_num[ctx], num_x[tgt]], dim=1)
                    cat = torch.cat([self.train_cat[ctx], cat_x[tgt]], dim=1)
                    p = torch.sigmoid(model(num, cat)[:, k:].double())
                    total.index_add_(0, tgt.reshape(-1), p.reshape(-1))
                    count.index_add_(0, tgt.reshape(-1), torch.ones_like(p).reshape(-1))
        return total / count


def sample_params(rng: np.random.Generator) -> dict[str, Any]:
    def log_uniform(lo: float, hi: float) -> float:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    return {
        "d": int(rng.choice([64, 128, 256])),
        "dropout": float(rng.uniform(0.0, 0.3)),
        "lr": log_uniform(1e-4, 3e-3),
        "weight_decay": 0.0 if rng.random() < 0.3 else log_uniform(1e-6, 1e-3),
    }


# ---------- fit ----------

def fit(train, val, spec, seed, cfg):
    import torch
    import torch.nn.functional as F  # noqa: N812
    from sklearn.metrics import roc_auc_score

    from leadrank.models import Fitted

    cfg = DEFAULTS | dict(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    TransductiveNet = _build_classes()

    enc = Encoder(spec, [train, val], seed).fit(train)

    def tensors(df):
        num, cat = enc.transform(df)
        return torch.as_tensor(num, device=device), torch.as_tensor(cat, device=device)

    tr_num, tr_cat = tensors(train)
    va_num, va_cat = tensors(val)
    tr_y = torch.as_tensor(train[LABEL].to_numpy(np.float32), device=device)
    va_y = val[LABEL].to_numpy()
    k, s, draws = int(cfg["set_size"]), int(cfg["sets_per_step"]), int(cfg["context_draws"])
    bs = k * s
    n = len(train)
    steps = max(math.ceil(n / bs), int(cfg["min_steps_per_epoch"]))
    print(f"transductive: {n} rows, {enc.n_num} numeric inputs, {sum(enc.cardinalities)} one-hot, "
          f"{int(cfg['n_trials'])} trials, device={device}", flush=True)

    rng = np.random.default_rng([seed, 2])  # own stream: subsets use default_rng(seed), XGBoost [seed, 1]
    trials, best = [], None
    for t in range(int(cfg["n_trials"])):
        params = sample_params(rng)
        trial_seed = seed * 1000 + t
        torch.manual_seed(trial_seed)
        start = time.perf_counter()
        model = TransductiveNet(enc.n_num, enc.cardinalities, params["d"], params["dropout"],
                                bool(cfg["residual"])).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        sets = _Sets(torch, device, tr_num, tr_cat, va_num, va_cat, k, s, trial_seed + 1)
        gen = torch.Generator(device="cpu").manual_seed(trial_seed)
        best_auc, best_epoch, best_state, stale = float("-inf"), -1, None, 0
        for epoch in range(int(cfg["max_epochs"])):
            model.train()
            order = torch.cat([torch.randperm(n, generator=gen) for _ in range(math.ceil(steps * bs / n))])
            order = order.to(device)
            for step in range(steps):
                logits, y = sets.train_logits(model, tr_y, order[step * bs:(step + 1) * bs])
                loss = F.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            scores = sets.predict(model, va_num, va_cat, draws).cpu().numpy()
            if not np.isfinite(scores).all():  # a diverging learning rate: stop this trial
                break
            auc = float(roc_auc_score(va_y, scores))
            if auc > best_auc:
                best_auc, best_epoch, stale = auc, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= int(cfg["patience"]):
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        record = params | {"best_epoch": best_epoch, "val_auc": best_auc}
        trials.append(record)
        print(f"  trial {t}: val_auc={best_auc:.4f} best_epoch={best_epoch} "
              f"({time.perf_counter() - start:.0f}s) {params}", flush=True)
        if best is None or best_auc > best[0]:
            if best is not None:
                best[2].cpu()
            best = (best_auc, record, model, sets)
        else:
            model.cpu()
        if device == "cuda":
            torch.cuda.empty_cache()

    if best is None or not np.isfinite(best[0]):
        raise RuntimeError("transductive: no trial produced finite validation scores")
    auc, record, model, sets = best

    def predict(df: pd.DataFrame) -> np.ndarray:
        num, cat = tensors(df)
        return sets.predict(model, num, cat, draws).cpu().numpy()

    return Fitted(
        name="transductive",
        params={key: v for key, v in record.items() if key != "val_auc"} | {
            k_: cfg[k_] for k_ in ("set_size", "sets_per_step", "context_draws", "residual")},
        val_auc=auc,
        trials=trials,
        predict=predict,
    )
