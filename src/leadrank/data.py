"""Homesite Quote Conversion, prepared the way TabReD does, with its time-based split.

    df, spec = load(Path("data/raw/train.csv"))      # or the Kaggle zip
    train = training_subset(df, 2000, seed=1)       # None means the whole training window
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]

Build the cache once before launching array jobs, so twelve tasks don't all parse the CSV at once:

    python -m leadrank.data --data data/raw/train.csv

Mirrored from TabReD's preprocessing/homesite.py (Apache-2.0):
- drop QuoteNumber; parse Original_Quote_Date; add day_of_week, day_of_month, day_of_year and month
  as numeric features;
- in columns whose name ends in A or B (ordinal codes), -1 means missing;
- drop columns that are entirely missing;
- a column with exactly two distinct values, counting missing as a value, is binary: N/Y becomes 0/1,
  and a column whose two values are "something" and missing becomes "is present";
- every other text column is categorical, with categories under 1% grouped into one code; the rest
  are numeric;
- split: train before February 2015, validation February-March 2015, test April-May 2015.

One deliberate change (reported in section C): category frequencies are counted on the training
window only. TabReD counts them over all rows, test months included. A category that is rare or unseen
in the training window gets the shared "other" code.

Categorical columns hold integer codes stored as float32 (NaN = missing), so every feature column is
numeric. Each model decides how to embed or one-hot them.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = "QuoteConversion_Flag"
TIME = "timestamp"
SPLIT = "split"
MIN_CATEGORY_SHARE = 0.01

CACHE = Path("data/processed/homesite.parquet")
# Bump when the preparation changes, so an old cache is rebuilt instead of silently reused.
PREP_VERSION = 1

# TabReD's Homesite split. load() refuses to return anything else.
EXPECTED_ROWS = {"train": 224_320, "val": 20_138, "test": 16_295}
EXPECTED_POSITIVES = {"train": 42_349, "val": 3_397, "test": 3_148}


@dataclass(frozen=True)
class FeatureSpec:
    numeric: list[str]
    binary: list[str]
    categorical: list[str]

    @property
    def all(self) -> list[str]:
        return self.numeric + self.binary + self.categorical


# ---------------------------------------------------------------------------------------------------
# Reading and preparing
# ---------------------------------------------------------------------------------------------------

def read_raw(path: Path) -> pd.DataFrame:
    """Read train.csv, train.csv.zip, or the full Kaggle bundle (which nests train.csv.zip)."""
    path = Path(path)
    if path.suffix != ".zip":
        return pd.read_csv(path, low_memory=False)
    with zipfile.ZipFile(path) as outer:
        names = outer.namelist()
        if "train.csv" in names:
            return pd.read_csv(io.BytesIO(outer.read("train.csv")), low_memory=False)
        if "train.csv.zip" in names:
            with zipfile.ZipFile(io.BytesIO(outer.read("train.csv.zip"))) as inner:
                return pd.read_csv(io.BytesIO(inner.read("train.csv")), low_memory=False)
    raise FileNotFoundError(f"no train.csv inside {path} (found {names})")


def assign_split(ts: pd.Series) -> pd.Series:
    """TabReD's split by calendar month. Every row must land in exactly one window."""
    year, month = ts.dt.year, ts.dt.month
    out = pd.Series(pd.NA, index=ts.index, dtype="string")
    out[ts < pd.Timestamp("2015-02-01")] = "train"
    out[(year == 2015) & month.isin([2, 3])] = "val"
    out[(year == 2015) & month.isin([4, 5])] = "test"
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} rows fall outside every split window")
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(raw["Original_Quote_Date"])
    df = raw.drop(columns=["QuoteNumber", "Original_Quote_Date"])
    ordinal = [c for c in df.columns if c.endswith(("A", "B"))]
    df[ordinal] = df[ordinal].replace(-1, np.nan)
    dates = pd.DataFrame({
        TIME: ts,
        "day_of_week": ts.dt.day_of_week + 1,  # TabReD uses polars weekday(): Monday=1 ... Sunday=7
        "day_of_month": ts.dt.day,
        "day_of_year": ts.dt.day_of_year,
        "month": ts.dt.month,
    })
    df = pd.concat([df, dates], axis=1)
    all_missing = [c for c in df.columns if df[c].isna().all()]
    # copy() consolidates the ~300 columns into one block (avoids pandas fragmentation warnings)
    return df.drop(columns=all_missing).sort_values(TIME, kind="stable").reset_index(drop=True).copy()


def feature_spec(df: pd.DataFrame) -> FeatureSpec:
    candidates = [c for c in df.columns if c not in (LABEL, TIME, SPLIT)]
    binary = [c for c in candidates if df[c].nunique(dropna=False) == 2]
    categorical = [c for c in candidates if c not in binary and not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in candidates if c not in binary and c not in categorical]
    return FeatureSpec(numeric=sorted(numeric), binary=sorted(binary), categorical=sorted(categorical))


def encode_binary(col: pd.Series) -> pd.Series:
    if col.isna().any():
        return col.notna().astype("float32")
    if not pd.api.types.is_numeric_dtype(col):
        mapped = col.map({"N": 0.0, "Y": 1.0})
        if mapped.isna().any():
            raise ValueError(f"binary text column {col.name} has values other than N/Y: {sorted(col.unique())}")
        return mapped.astype("float32")
    return col.astype("float32")


def category_codes(train_col: pd.Series, min_share: float = MIN_CATEGORY_SHARE) -> dict[str, int]:
    """Codes 0..k-1 for categories at or above min_share of the training rows; everything else gets k."""
    shares = train_col.dropna().value_counts() / len(train_col)
    kept = sorted(shares[shares >= min_share].index.astype(str))
    return {v: i for i, v in enumerate(kept)}


def encode_categorical(col: pd.Series, codes: dict[str, int]) -> pd.Series:
    other = len(codes)
    out = col.astype("string").map(lambda v: np.nan if pd.isna(v) else codes.get(v, other))
    return out.astype("float32")


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, FeatureSpec, dict[str, dict[str, int]]]:
    """Raw Kaggle table -> (prepared table with label, timestamp and split; spec; category codes)."""
    df = clean(raw)
    df[SPLIT] = assign_split(df[TIME])
    spec = feature_spec(df)
    in_train = df[SPLIT] == "train"
    cols: dict[str, pd.Series] = {}
    for c in spec.numeric:
        cols[c] = pd.to_numeric(df[c], errors="raise").astype("float32")
    for c in spec.binary:
        cols[c] = encode_binary(df[c])
    vocab = {c: category_codes(df.loc[in_train, c]) for c in spec.categorical}
    for c in spec.categorical:
        cols[c] = encode_categorical(df[c], vocab[c])
    cols[LABEL] = df[LABEL].astype("int8")
    cols[TIME] = df[TIME]
    cols[SPLIT] = df[SPLIT].astype(str)
    return pd.DataFrame(cols), spec, vocab


def split_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        "rows": {k: int(v) for k, v in df[SPLIT].value_counts().items()},
        "positives": {k: int(v) for k, v in df.groupby(SPLIT)[LABEL].sum().items()},
    }


def check_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Fail loudly unless rows and positives per split equal TabReD's."""
    got = split_counts(df)
    if got["rows"] != EXPECTED_ROWS or got["positives"] != EXPECTED_POSITIVES:
        raise ValueError(
            f"split counts do not match TabReD: got {got}, "
            f"expected rows {EXPECTED_ROWS} and positives {EXPECTED_POSITIVES}"
        )
    if df[LABEL].isna().any():
        raise ValueError("missing labels")
    return got


# ---------------------------------------------------------------------------------------------------
# Cache and public API
# ---------------------------------------------------------------------------------------------------

def _meta_path(cache: Path) -> Path:
    return cache.with_suffix(".json")


def _raw_stamp(raw_path: Path) -> dict:
    return {"name": raw_path.name, "bytes": raw_path.stat().st_size}


def _cache_is_valid(cache: Path, raw_path: Path) -> bool:
    meta_path = _meta_path(cache)
    if not (cache.exists() and meta_path.exists()):
        return False
    meta = json.loads(meta_path.read_text())
    if meta.get("prep_version") != PREP_VERSION:
        return False
    # No raw file (for example a node that only has the cache): trust the cache.
    return not raw_path.exists() or meta.get("raw") == _raw_stamp(raw_path)


def _atomic_write(path: Path, write) -> None:
    """Write to a per-process temporary file, then rename: concurrent jobs never see half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def build_cache(raw_path: Path, cache: Path = CACHE) -> tuple[pd.DataFrame, FeatureSpec]:
    df, spec, vocab = prepare(read_raw(raw_path))
    counts = check_counts(df)
    cache.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "prep_version": PREP_VERSION,
        "raw": _raw_stamp(raw_path),
        "counts": counts,
        "spec": asdict(spec),
        "category_codes": vocab,
    }
    _atomic_write(cache, lambda p: df.to_parquet(p, index=False))
    _atomic_write(_meta_path(cache), lambda p: p.write_text(json.dumps(meta, indent=1)))
    return df, spec


def load(raw_path: Path, cache: Path = CACHE) -> tuple[pd.DataFrame, FeatureSpec]:
    """Prepared Homesite table and its FeatureSpec. Reads the parquet cache, building it if needed.

    The returned table has every feature in `spec`, the label `QuoteConversion_Flag`, `timestamp`, and
    `split` (train / val / test). Raises ValueError unless the split counts equal TabReD's.
    """
    raw_path, cache = Path(raw_path), Path(cache)
    if not _cache_is_valid(cache, raw_path):
        if not raw_path.exists():
            raise FileNotFoundError(f"{raw_path} not found and no valid cache at {cache}")
        return build_cache(raw_path, cache)
    df = pd.read_parquet(cache)
    df[SPLIT] = df[SPLIT].astype(str)
    check_counts(df)
    spec = FeatureSpec(**json.loads(_meta_path(cache).read_text())["spec"])
    return df, spec


def training_subset(df: pd.DataFrame, size: int | None, seed: int) -> pd.DataFrame:
    """`size` rows drawn without replacement from the whole training window, a fresh draw per seed.

    None (or a size at least as large as the window) means the whole window. Validation and test never
    change, so every model is judged on quotes newer than anything it learned from.
    """
    train = df[df[SPLIT] == "train"]
    if size is None or size >= len(train):
        return train
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(train), size=size, replace=False))
    return train.iloc[picked]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m leadrank.data", description="Build the Homesite cache.")
    p.add_argument("--data", type=Path, default=Path("data/raw/train.csv"), help="Kaggle train.csv or zip")
    p.add_argument("--cache", type=Path, default=CACHE)
    args = p.parse_args(argv)
    df, spec = build_cache(args.data, args.cache)
    counts = split_counts(df)
    print(f"wrote {args.cache}: {len(df)} rows, {len(spec.all)} features "
          f"({len(spec.numeric)} numeric, {len(spec.binary)} binary, {len(spec.categorical)} categorical)")
    for s in ("train", "val", "test"):
        print(f"  {s:5s} rows={counts['rows'][s]:>7,} positives={counts['positives'][s]:>6,}")
    print("split counts match TabReD")


if __name__ == "__main__":
    main()
