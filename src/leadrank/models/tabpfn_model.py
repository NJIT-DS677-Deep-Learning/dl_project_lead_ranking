"""TabPFN (registry name `tabpfn`): a pretrained model that reads the training subset as its context.

Not tuned: default settings, one configuration. That is the point of the comparison (WORK_PLAN.md,
section 2), and section B says so. The validation months are only scored, to report val_auc.

Weights: the installed `tabpfn` package's default checkpoint (TabPFN-3.5, non-commercial licence). On
Wulver they are downloaded once on the login node into TABPFN_MODEL_CACHE_DIR; jobs read them from there.
Categorical codes are passed as numbers, as in the memory test (validation AUC 0.946 at 2,000 rows).

cfg keys (experiments/config.yaml, models.tabpfn): none are needed; n_trials is ignored.
"""
from __future__ import annotations

import inspect
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from leadrank.data import LABEL


def fit(train, val, spec, seed, cfg):
    import tabpfn
    from tabpfn import TabPFNClassifier

    from leadrank.models import Fitted

    kwargs = {}
    if "random_state" in inspect.signature(TabPFNClassifier).parameters:
        kwargs["random_state"] = seed  # TabPFN's own ensembling randomness follows the run's seed
    print(f"tabpfn {tabpfn.__version__}: {len(train)} context rows | "
          f"weights dir {os.environ.get('TABPFN_MODEL_CACHE_DIR', '(default cache)')} | {kwargs}", flush=True)

    def x(df):
        return df[spec.all].to_numpy(np.float32)

    clf = TabPFNClassifier(**kwargs)
    clf.fit(x(train), train[LABEL].to_numpy())
    val_auc = float(roc_auc_score(val[LABEL].to_numpy(), clf.predict_proba(x(val))[:, 1]))
    print(f"  val_auc={val_auc:.4f}", flush=True)
    return Fitted(
        name="tabpfn",
        params={"tabpfn_version": tabpfn.__version__, "checkpoint": "package default", **kwargs},
        val_auc=val_auc,
        trials=1,
        predict=lambda df: clf.predict_proba(x(df))[:, 1],
    )
