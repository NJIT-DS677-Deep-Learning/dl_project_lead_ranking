"""Feature encoding for our neural models (MLP, FT-Transformer), as TabReD does it.

- Numeric columns: quantile-transformed to a normal distribution, fitted on the
  training subset with tiny noise added (TabReD's "noisy-quantile"). Missing
  values become 0, the mean after the transform.
- Binary columns: kept as 0/1, with missing values as 0.
- Categorical columns: integer codes for the categories seen in the training
  subset. A category never seen in training gets the code `cardinality`, which
  the MLP one-hot encodes as all zeros.

Everything is fitted on the training subset only, so a 500-row run never sees
the rest of the training window.
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

TARGET = "QuoteConversion_Flag"
MISSING = "__missing__"


class Deadline:
    """When to stop training: `margin_s` seconds before the Slurm job's time limit.

    Slurm gives each job its end time in SLURM_JOB_END_TIME. Past the deadline,
    a search starts no new trial and a running trial stops after its current
    epoch, keeping its best epoch so far. A job that would otherwise be killed
    then still writes its result, marked as cut short. Outside Slurm there is no
    deadline.
    """

    def __init__(self, margin_s: float):
        end = os.environ.get("SLURM_JOB_END_TIME")
        self.at = float(end) - float(margin_s) if end else None

    def passed(self) -> bool:
        return self.at is not None and time.time() > self.at


def check_params(params: dict, expected: set[str], model: str) -> dict:
    """A fixed configuration from config.yaml, with exactly the keys the model's search space has."""
    params = dict(params)
    if set(params) != expected:
        raise ValueError(f"{model} params need exactly {sorted(expected)}, got {sorted(params)}")
    return params


def batch_size_for(n: int, cap: int) -> int:
    """min(cap, n / 16), at least 32: every epoch takes at least about 16 optimizer steps.

    With TabReD's fixed batch of 1024, a 500-row subset would get one step per
    epoch, and early stopping (patience 16 epochs) would end training after
    about 16 steps.
    """
    return min(cap, max(32, n // 16))


def labels(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].to_numpy(dtype=np.float32)


def as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Categorical values as strings, with missing values as their own category."""
    return frame.astype("string").fillna(MISSING)


class TabularEncoder:
    def __init__(self, spec, seed: int):
        self.numeric, self.binary, self.categorical = list(spec.numeric), list(spec.binary), list(spec.categorical)
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> TabularEncoder:
        if self.numeric:
            x = train[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan)
            x = x + np.random.RandomState(self.seed).normal(0.0, 1e-5, x.shape).astype(np.float32)
            self.quantiles = QuantileTransformer(
                n_quantiles=max(min(len(train) // 30, 1000), 10),
                output_distribution="normal", subsample=1_000_000_000, random_state=self.seed,
            )
            with warnings.catch_warnings():  # columns that are all missing in a small subset
                warnings.simplefilter("ignore", RuntimeWarning)
                self.quantiles.fit(x)
        text = as_text(train[self.categorical])
        self.categories = [pd.Index(sorted(text[c].unique())) for c in self.categorical]
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(c) for c in self.categories]

    @property
    def n_continuous(self) -> int:
        return len(self.numeric) + len(self.binary)

    def continuous(self, df: pd.DataFrame) -> np.ndarray:
        """Numeric then binary columns, float32, no missing values."""
        parts = []
        if self.numeric:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                x = self.quantiles.transform(df[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan))
            parts.append(np.nan_to_num(x))
        if self.binary:
            parts.append(df[self.binary].to_numpy(dtype=np.float32, na_value=0.0))
        return np.concatenate(parts, axis=1).astype(np.float32) if parts else np.zeros((len(df), 0), np.float32)

    def codes(self, df: pd.DataFrame) -> np.ndarray:
        """Category codes, int64; unseen categories get the code `cardinality`."""
        text = as_text(df[self.categorical])
        out = np.empty((len(df), len(self.categorical)), dtype=np.int64)
        for j, (col, cats) in enumerate(zip(self.categorical, self.categories)):
            code = cats.get_indexer(text[col])
            out[:, j] = np.where(code < 0, len(cats), code)
        return out

    def one_hot(self, df: pd.DataFrame) -> np.ndarray:
        """One-hot categories, float32; an unseen category is a row of zeros."""
        codes = self.codes(df)
        blocks = [np.eye(card + 1, dtype=np.float32)[codes[:, j], :card] for j, card in enumerate(self.cardinalities)]
        return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(df), 0), np.float32)
