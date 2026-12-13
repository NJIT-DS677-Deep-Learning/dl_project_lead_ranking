"""leadrank.data on a small synthetic Homesite-shaped table, plus the real split counts when the data is here.

The real-data test skips unless data/raw/train.csv (or the zip) exists, so it passes on GitHub.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leadrank import data
from leadrank.data import LABEL, SPLIT, FeatureSpec, prepare, training_subset
from leadrank.models import REGISTRY, Fitted

RAW = next((p for p in (Path("data/raw/train.csv"), Path("data/raw/train.csv.zip")) if p.exists()), None)


def raw_table(seed: int = 0) -> pd.DataFrame:
    """Columns shaped like Kaggle's train.csv: dates across all three windows, ordinal -1s, N/Y flags."""
    rng = np.random.default_rng(seed)
    dates = (
        list(pd.date_range("2014-06-01", "2015-01-31", freq="D"))
        + list(pd.date_range("2015-02-01", "2015-03-31", freq="D"))
        + list(pd.date_range("2015-04-01", "2015-05-31", freq="D"))
    )
    n = len(dates)
    # A category seen only after January 2015, and one rare in training: both must get the "other" code.
    region = rng.choice(["AA", "BB", "CC"], n, p=[0.6, 0.395, 0.005])
    late = np.array([d >= pd.Timestamp("2015-02-01") for d in dates])
    region[late & (rng.random(n) < 0.3)] = "ZZ"
    return pd.DataFrame({
        "QuoteNumber": np.arange(n),
        "Original_Quote_Date": [d.strftime("%Y-%m-%d") for d in dates],
        LABEL: rng.integers(0, 2, n),
        "Field6": region,
        "Field12": rng.choice(["N", "Y"], n),
        "PropertyField29": np.where(rng.random(n) < 0.5, 1.0, np.nan),  # present vs. missing -> binary
        "CoverageField1A": rng.choice([-1, 1, 2, 3, 4], n),
        "SalesField8": rng.normal(1000, 200, n),
        "GeographicField10A": -1,  # entirely missing once -1 becomes NaN -> dropped
    })


def test_prepare_split_spec_and_encodings():
    df, spec, vocab = prepare(raw_table())
    assert set(df[SPLIT]) == {"train", "val", "test"}
    assert (df.loc[df[SPLIT] == "train", "timestamp"] < "2015-02-01").all()
    assert df.loc[df[SPLIT] == "test", "timestamp"].dt.month.isin([4, 5]).all()
    assert df["timestamp"].is_monotonic_increasing

    assert "QuoteNumber" not in df and "GeographicField10A" not in df
    assert spec.binary == ["Field12", "PropertyField29"]
    assert spec.categorical == ["Field6"]
    assert set(spec.numeric) == {"CoverageField1A", "SalesField8", "day_of_week", "day_of_month",
                                 "day_of_year", "month"}
    assert df["CoverageField1A"].isna().any()  # -1 became missing
    assert set(df["Field12"].unique()) <= {0.0, 1.0}
    assert set(df["PropertyField29"].unique()) <= {0.0, 1.0}
    assert df["day_of_week"].between(1, 7).all()

    # Category codes come from the training window only: rare "CC" and unseen "ZZ" share the other code.
    assert vocab["Field6"] == {"AA": 0, "BB": 1}
    other = df.loc[df["Field6"] == 2]
    assert len(other) and set(other[SPLIT]) >= {"val", "test"}
    assert all(df[c].dtype == np.float32 for c in spec.all)


def test_counts_are_checked():
    df, _, _ = prepare(raw_table())
    with pytest.raises(ValueError, match="do not match TabReD"):
        data.check_counts(df)


def test_training_subset():
    df, _, _ = prepare(raw_table())
    n_train = int((df[SPLIT] == "train").sum())
    a, b, c = training_subset(df, 50, 0), training_subset(df, 50, 0), training_subset(df, 50, 1)
    assert len(a) == 50 and (a[SPLIT] == "train").all()
    assert a.index.equals(b.index)  # same seed, same draw
    assert not a.index.equals(c.index)  # fresh draw per seed
    assert a.index.is_unique and a.index.is_monotonic_increasing
    assert len(training_subset(df, None, 0)) == n_train
    assert len(training_subset(df, 10 * n_train, 0)) == n_train


def test_cache_round_trip(tmp_path, monkeypatch):
    """load() builds the cache once, then reads it back with the same table and spec."""
    raw = tmp_path / "train.csv"
    raw_table().to_csv(raw, index=False)
    monkeypatch.setattr(data, "check_counts", data.split_counts)  # synthetic counts aren't TabReD's
    cache = tmp_path / "processed" / "homesite.parquet"
    built, spec = data.load(raw, cache)
    assert cache.exists() and cache.with_suffix(".json").exists()
    reread, spec2 = data.load(raw, cache)
    assert spec2 == spec and isinstance(spec2, FeatureSpec)
    pd.testing.assert_frame_equal(built.reset_index(drop=True), reread, check_dtype=False)
    assert not list(cache.parent.glob("*.tmp"))


def test_model_interface():
    assert set(REGISTRY) == {"logreg", "xgboost", "xgboost_cv", "mlp", "ft_transformer", "tabpfn", "transductive"}
    f = Fitted(name="x", params={}, val_auc=0.5, trials=1, predict=lambda df: np.zeros(len(df)))
    assert f.predict(pd.DataFrame({"a": [1, 2]})).shape == (2,)


@pytest.mark.skipif(RAW is None, reason="data/raw/train.csv not present")
def test_real_split_counts(tmp_path):
    df, spec = data.load(RAW, tmp_path / "homesite.parquet")
    assert data.split_counts(df)["rows"] == data.EXPECTED_ROWS
    assert (len(spec.numeric), len(spec.binary), len(spec.categorical)) == (253, 23, 23)
