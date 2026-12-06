"""Logistic regression (registry name `logreg`), the simplest baseline.

Numeric columns are median-imputed and standardized, binary columns kept as
0/1, and categorical columns one-hot encoded (a category unseen in training is
all zeros). The inverse regularization strength C is tuned on validation ROC
AUC over a log-spaced grid from 1e-4 to 100 with `n_trials` points.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from leadrank.models._tabular import as_text, labels

DEFAULTS = {"n_trials": 10, "max_iter": 1000}


def preprocessor(spec) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()),
             list(spec.numeric)),
            ("bin", SimpleImputer(strategy="most_frequent", keep_empty_features=True), list(spec.binary)),
            ("cat", make_pipeline(FunctionTransformer(as_text), OneHotEncoder(handle_unknown="ignore")),
             list(spec.categorical)),
        ],
        sparse_threshold=0.0,  # dense: mostly numeric columns
    )


def fit(train, val, spec, seed, cfg):
    from leadrank.models import Fitted

    cfg = DEFAULTS | dict(cfg)
    n_trials = int(cfg["n_trials"])
    grid = np.logspace(-4, 2, n_trials) if n_trials > 1 else np.array([1.0])

    pre = preprocessor(spec)
    x_train, y_train = pre.fit_transform(train), labels(train)
    x_val, y_val = pre.transform(val), labels(val)
    print(f"logreg: {x_train.shape[1]} encoded features, {len(grid)} values of C", flush=True)

    trials, best = [], None
    for c in grid:
        start = time.perf_counter()
        model = LogisticRegression(C=c, max_iter=int(cfg["max_iter"]), random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        auc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        trials.append({"C": float(c), "val_auc": auc, "converged": converged})
        print(f"  C={c:.2e} val_auc={auc:.4f} converged={converged} ({time.perf_counter() - start:.1f}s)", flush=True)
        if best is None or auc > best[0]:
            best = (auc, c, model)

    auc, c, model = best
    return Fitted(
        name="logreg",
        params={"C": float(c), "max_iter": int(cfg["max_iter"])},
        val_auc=float(auc),
        trials=trials,
        predict=lambda df: model.predict_proba(pre.transform(df))[:, 1],
    )
