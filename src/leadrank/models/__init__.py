"""The model interface every model follows, and the registry `leadrank.run` looks names up in.

Every model is one function:

    fit(train: pd.DataFrame, val: pd.DataFrame, spec: FeatureSpec, seed: int, cfg: dict) -> Fitted

- `train` and `val` are slices of the table from `leadrank.data.load` (features, label, timestamp, split).
- `cfg` is the model's entry under `models:` in experiments/config.yaml, e.g. {"n_trials": 20}; it may be
  empty, in which case the model uses its own defaults.
- Tune on `val` only, choose by validation ROC AUC, never look at the test split.

To add a model, write `leadrank/models/<module>.py` with that `fit` and fill its slot below with
`_lazy("<module>")`. The module is imported only when that model runs, so a logistic regression job
never loads torch or TabPFN.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Fitted:
    name: str
    params: dict[str, Any]  # the chosen hyperparameters
    val_auc: float  # validation ROC AUC of the chosen configuration
    trials: int | list[dict[str, Any]]  # configurations tried: a count, or one record per configuration
    predict: Callable[[pd.DataFrame], np.ndarray] = field(repr=False)  # conversion probability per row


def _lazy(module: str, function: str = "fit") -> Callable[..., Fitted]:
    """`function` (default `fit`) from leadrank.models.<module>, imported on first call."""

    def fit(train, val, spec, seed, cfg):
        return getattr(importlib.import_module(f"leadrank.models.{module}"), function)(train, val, spec, seed, cfg)

    fit.__qualname__ = f"{module}.{function}"
    return fit


# Registry names are also the --model values of `python -m leadrank.run`. None = not written yet.
# Module names avoid `xgboost.py` / `tabpfn.py`, which would read like the libraries they wrap.
REGISTRY: dict[str, Callable[..., Fitted] | None] = {
    "logreg": _lazy("logreg"),  # Nikunj
    "xgboost": _lazy("xgboost_model"),  # Irteza
    "xgboost_cv": _lazy("xgboost_model", "fit_cv"),  # issue #10: tuned without validation labels
    "mlp": _lazy("mlp"),  # Nikunj
    "ft_transformer": _lazy("ft_transformer"),  # Nikunj
    "tabpfn": _lazy("tabpfn_model"),  # Irteza
    "transductive": _lazy("transductive"),  # Irteza
}
