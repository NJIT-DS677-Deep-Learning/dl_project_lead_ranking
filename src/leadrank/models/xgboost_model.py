"""Tuned XGBoost (registry name `xgboost`): the baseline the claim is measured against.

Random search over `n_trials` configurations, each trained with early stopping on the validation months
and chosen by validation ROC AUC. Categorical codes use XGBoost's native categorical splits. The search
space is the one that reproduced TabReD's full-data AUC (0.9600 vs. 0.9601) in earlier work, with
min_child_weight capped by training size so 500-row trees can still split.

cfg keys (experiments/config.yaml, models.xgboost): n_trials (30), device ("cpu"; "cuda" on a GPU job),
max_trees (5000), early_stopping (200).

`fit_cv` (registry name `xgboost_cv`) runs the same search but chooses by cross-validation inside the
training quotes, never reading the validation months' labels (issue #10).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from leadrank.data import LABEL

DEFAULTS = {"n_trials": 30, "device": "cpu", "max_trees": 5000, "early_stopping": 200}


def codebook(frames: list[pd.DataFrame], categorical: list[str]) -> dict[str, list[int]]:
    """Every category code seen in training or validation. A code seen only later is read as missing."""
    return {
        c: sorted({int(v) for df in frames for v in df[c].dropna().unique()})
        for c in categorical
    }


def as_frame(df: pd.DataFrame, spec, book: dict[str, list[int]]) -> pd.DataFrame:
    out = df[spec.all].copy()
    for c in spec.categorical:
        known = out[c].where(out[c].isin(book[c]))  # an unseen code becomes missing, explicitly
        out[c] = pd.Categorical(known, categories=book[c])
    return out


def max_child_weight(n_train: int, positive_rate: float = 0.19) -> float:
    """Largest min_child_weight a set this size can satisfy (a leaf's hessian sum is ~p(1-p) per row).

    Without the cap, a 500-row search can pick a weight no leaf reaches: the trees never split and AUC
    is 0.5.
    """
    return float(min(64.0, max(1.0, n_train * positive_rate * (1 - positive_rate) / 20)))


def sample_params(rng: np.random.Generator, n_train: int) -> dict[str, Any]:
    def log_uniform(lo: float, hi: float) -> float:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    return {
        "max_depth": int(rng.integers(3, 11)),
        "learning_rate": log_uniform(0.01, 0.2),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.3, 1.0)),
        "min_child_weight": log_uniform(0.5, max_child_weight(n_train)),
        "reg_lambda": log_uniform(0.1, 10.0),
    }


def fit(train, val, spec, seed, cfg):
    import xgboost as xgb

    from leadrank.models import Fitted

    cfg = DEFAULTS | dict(cfg)
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or None  # Slurm's share, not the whole node
    book = codebook([train, val], spec.categorical)
    xt, xv = as_frame(train, spec, book), as_frame(val, spec, book)
    yt, yv = train[LABEL].to_numpy(), val[LABEL].to_numpy()
    rng = np.random.default_rng([seed, 1])  # own stream: training_subset uses default_rng(seed)
    print(f"xgboost: {len(train)} rows, {int(cfg['n_trials'])} trials, device={cfg['device']}, "
          f"n_jobs={n_jobs}", flush=True)

    trials, best = [], None
    for t in range(int(cfg["n_trials"])):
        params = sample_params(rng, len(train))
        start = time.perf_counter()
        model = xgb.XGBClassifier(
            **params,
            n_estimators=int(cfg["max_trees"]),
            early_stopping_rounds=int(cfg["early_stopping"]),  # on the validation months
            eval_metric="logloss",
            tree_method="hist",
            device=cfg["device"],
            enable_categorical=True,
            max_cat_to_onehot=1,
            n_jobs=n_jobs,
            random_state=seed,
        ).fit(xt, yt, eval_set=[(xv, yv)], verbose=False)
        auc = float(roc_auc_score(yv, model.predict_proba(xv)[:, 1]))
        record = params | {"best_iteration": int(model.best_iteration), "val_auc": auc}
        trials.append(record)
        print(f"  trial {t}: val_auc={auc:.4f} trees={model.best_iteration + 1} "
              f"({time.perf_counter() - start:.0f}s) {params}", flush=True)
        if best is None or auc > best[0]:
            best = (auc, record, model)

    auc, record, model = best
    return Fitted(
        name="xgboost",
        params={k: v for k, v in record.items() if k != "val_auc"},
        val_auc=auc,
        trials=trials,
        predict=lambda df: model.predict_proba(as_frame(df, spec, book))[:, 1],
    )


CV_DEFAULTS = DEFAULTS | {"folds": 5}


def fit_cv(train, val, spec, seed, cfg):
    """XGBoost tuned on the training quotes alone (registry name `xgboost_cv`, issue #10).

    A business with 500 labelled quotes has no 20,000 labelled validation quotes, so this version never
    learns from the validation months' labels. The search is the one in `fit`: the same `n_trials`
    configurations from `sample_params`, drawn from the same seed stream, with the same min_child_weight
    cap. Only the selection changes:
    - each configuration is scored by stratified k-fold cross-validation inside the training quotes,
      with early stopping in each fold on that fold's held-out part;
    - the best mean fold ROC AUC wins;
    - the model is refit on all training quotes with the mean best tree count across folds.
    Validation labels are read once, after the model is final, only to report val_auc.

    cfg keys (experiments/config.yaml, models.xgboost_cv): those of `fit`, plus folds (5).
    """
    import xgboost as xgb
    from sklearn.model_selection import StratifiedKFold

    from leadrank.models import Fitted

    cfg = CV_DEFAULTS | dict(cfg)
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or None
    book = codebook([train, val], spec.categorical)  # category codes from features only, as in fit
    xt, yt = as_frame(train, spec, book), train[LABEL].to_numpy()
    folds = list(StratifiedKFold(n_splits=int(cfg["folds"]), shuffle=True, random_state=seed).split(xt, yt))
    rng = np.random.default_rng([seed, 1])  # fit's stream, so both versions try the same configurations
    print(f"xgboost_cv: {len(train)} rows, {int(cfg['n_trials'])} trials x {len(folds)} folds, "
          f"device={cfg['device']}, n_jobs={n_jobs}", flush=True)

    def booster(params: dict[str, Any], n_trees: int, early_stopping: int | None):
        return xgb.XGBClassifier(
            **params, n_estimators=n_trees, early_stopping_rounds=early_stopping, eval_metric="logloss",
            tree_method="hist", device=cfg["device"], enable_categorical=True, max_cat_to_onehot=1,
            n_jobs=n_jobs, random_state=seed,
        )

    trials, best, best_params = [], None, None
    for t in range(int(cfg["n_trials"])):
        params = sample_params(rng, len(train))
        start = time.perf_counter()
        aucs, trees = [], []
        for fit_rows, held_out in folds:
            model = booster(params, int(cfg["max_trees"]), int(cfg["early_stopping"])).fit(
                xt.iloc[fit_rows], yt[fit_rows], eval_set=[(xt.iloc[held_out], yt[held_out])], verbose=False)
            aucs.append(float(roc_auc_score(yt[held_out], model.predict_proba(xt.iloc[held_out])[:, 1])))
            trees.append(int(model.best_iteration) + 1)
        record = params | {"cv_auc": float(np.mean(aucs)), "fold_aucs": aucs, "fold_trees": trees}
        trials.append(record)
        print(f"  trial {t}: cv_auc={record['cv_auc']:.4f} trees/fold={trees} "
              f"({time.perf_counter() - start:.0f}s) {params}", flush=True)
        if best is None or record["cv_auc"] > best["cv_auc"]:
            best, best_params = record, params

    params = best_params
    n_trees = max(1, round(float(np.mean(best["fold_trees"]))))
    model = booster(params, n_trees, None).fit(xt, yt, verbose=False)

    def predict(df: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(as_frame(df, spec, book))[:, 1]

    val_auc = float(roc_auc_score(val[LABEL].to_numpy(), predict(val)))  # reported only, never used to choose
    print(f"  chosen: cv_auc={best['cv_auc']:.4f}, refit on all {len(train)} rows with {n_trees} trees, "
          f"val_auc={val_auc:.4f} (reported only)", flush=True)
    return Fitted(
        name="xgboost_cv",
        params=params | {"cv_auc": best["cv_auc"], "n_estimators": n_trees, "folds": len(folds)},
        val_auc=val_auc,
        trials=trials,
        predict=predict,
    )
