"""The model interface every model follows, and the registry `leadrank.run` looks names up in.

Every model is one function:

    fit(train: pd.DataFrame, val: pd.DataFrame, spec: FeatureSpec, seed: int, cfg: dict) -> Fitted

- `train` and `val` are slices of the table from `leadrank.data.load` (features, label, timestamp, split).
- `cfg` is the model's entry under `models:` in experiments/config.yaml, e.g. {"n_trials": 20}; it may be
  empty, in which case the model uses its own defaults.
- Tune on `val` only, choose by validation ROC AUC, never look at the test split.

To add a model, write `leadrank/models/<name>.py` with that `fit`, import `Fitted` inside `fit` (or at
module level; this package imports nothing heavy), and fill its slot below.
"""
from __future__ import annotations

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


# Registry names are also the --model values of `python -m leadrank.run`. None = not written yet.
REGISTRY: dict[str, Callable[..., Fitted] | None] = {
    "logreg": None,  # Nikunj
    "xgboost": None,  # Irteza
    "mlp": None,  # Nikunj
    "ft_transformer": None,  # Nikunj
    "tabpfn": None,  # Irteza
    "transductive": None,  # Irteza
}
