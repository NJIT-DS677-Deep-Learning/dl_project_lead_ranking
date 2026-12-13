"""Run one model at one training size and seed, and write one result JSON.

    python -m leadrank.run --model mlp --n-train 2000 --seed 1 --out experiments/results/mlp/n2000_s1.json
    python -m leadrank.run --model mlp --n-train full --seed 0 --out experiments/results/mlp/full_s0.json

Steps (WORK_PLAN.md, section 2): load the cached data, draw the training
subset, call the registered `fit`, score the test split once with
`leadrank.metrics.evaluate`, and write the JSON. Every number we report comes
from one of these files.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from leadrank.metrics import evaluate

MODELS = ("logreg", "xgboost", "xgboost_cv", "mlp", "ft_transformer", "tabpfn", "transductive")
TARGET = "QuoteConversion_Flag"  # Kaggle's label column, kept as is by leadrank.data
CONFIG = Path("experiments/config.yaml")


def parse_n_train(value: str) -> int | None:
    """`full` means the whole training window (None for training_subset)."""
    if value == "full":
        return None
    n = int(value)
    if n <= 0:
        raise ValueError(value)
    return n


def default_raw_path() -> Path:
    """data/raw/train.csv, or the Kaggle zip if only that was uploaded."""
    csv, zipped = Path("data/raw/train.csv"), Path("data/raw/train.csv.zip")
    return zipped if zipped.exists() and not csv.exists() else csv


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m leadrank.run", description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--n-train", required=True, type=parse_n_train, metavar="N|full",
                   help="training rows drawn from the training window, or 'full'")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path, help="result JSON to write")
    p.add_argument("--data", type=Path, default=default_raw_path(), help="Kaggle train.csv (or the zip)")
    p.add_argument("--config", type=Path, default=CONFIG, help="trial budgets per model")
    return p.parse_args(argv)


def model_cfg(path: Path, name: str, full: bool = False) -> dict:
    """This model's entry under `models:` in experiments/config.yaml.

    A bare number is read as the trial budget. An entry's `full:` block holds
    settings for full-data runs only (the replication), laid over the rest of
    the entry; sweep runs ignore it. A missing file or entry gives {}, and the
    model falls back to its own defaults (the log shows which applied).
    """
    if not path.exists():
        return {}
    entry = ((yaml.safe_load(path.read_text()) or {}).get("models") or {}).get(name)
    if entry is None:
        return {}
    cfg = {"n_trials": entry} if isinstance(entry, int) else dict(entry)
    for_full = cfg.pop("full", None) or {}
    return cfg | for_full if full else cfg


def get_fit(name: str):
    """The fit function registered under `name` in leadrank.models.REGISTRY."""
    fit = importlib.import_module("leadrank.models").REGISTRY.get(name)
    if fit is None:
        raise SystemExit(f"model {name!r} has no fit function registered in leadrank.models yet")
    return fit


def git_commit() -> str:
    """HEAD of the checkout the job ran from, marked -dirty if tracked files were edited."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        sha = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return ""
    return sha + ("-dirty" if dirty else "")


def peak_gpu_gib() -> float | None:
    """Peak GPU memory PyTorch allocated in this process, if the model used the GPU."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def count_trials(trials) -> int:
    """Fitted.trials may be the list of configurations tried or already a count."""
    return int(trials) if isinstance(trials, (int, np.integer)) else len(trials)


def to_json(obj):
    """numpy scalars and arrays in `params` (for example from Optuna) become plain JSON."""
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def write_scores(path: Path, prob: np.ndarray) -> None:
    """Per-quote test scores (float32, test-row order) for paired bootstrap intervals; atomic like the JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, prob.astype(np.float32))
    os.replace(tmp, path)


def write_json(path: Path, result: dict) -> None:
    """Write to a temporary file first, so a killed job never leaves half a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=to_json) + "\n")
    os.replace(tmp, path)


def main(argv=None) -> dict:
    args = parse_args(argv)
    size = "full" if args.n_train is None else args.n_train
    print(f"model={args.model} n_train={size} seed={args.seed} out={args.out}", flush=True)

    data = importlib.import_module("leadrank.data")
    df, spec = data.load(args.data)
    train = data.training_subset(df, args.n_train, args.seed)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    cfg = model_cfg(args.config, args.model, full=args.n_train is None)
    print(f"rows: train={len(train)} val={len(val)} test={len(test)} | cfg={cfg or 'model defaults'}", flush=True)

    fit = get_fit(args.model)
    random.seed(args.seed)
    np.random.seed(args.seed)
    start = time.perf_counter()
    fitted = fit(train, val, spec, args.seed, cfg)
    prob = np.asarray(fitted.predict(test), dtype=float).ravel()
    runtime = time.perf_counter() - start  # fit (with tuning) plus test scoring, not data loading

    if prob.shape != (len(test),) or not np.isfinite(prob).all():
        raise RuntimeError(f"{args.model} returned {prob.shape} scores (finite: {np.isfinite(prob).all()}) "
                           f"for {len(test)} test rows")
    metrics = evaluate(test[TARGET].to_numpy(), prob)

    result = {
        "model": args.model,
        "n_train": len(train),
        "full": args.n_train is None,
        "seed": args.seed,
        "test": {k: float(v) for k, v in metrics.items()},
        "val_auc": float(fitted.val_auc),
        "trials": count_trials(fitted.trials),
        "params": fitted.params,
        "cfg": cfg,
        "runtime_s": round(runtime, 2),
        "peak_gpu_gib": peak_gpu_gib(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "host": socket.gethostname(),
        "git_commit": git_commit(),
    }
    # Scores first, then the JSON: a result file never exists without its scores.
    write_scores(args.out.with_suffix(".scores.npy"), prob)
    write_json(args.out, result)
    t = result["test"]
    print(f"test capture={t['capture']:.4f} ({t['capture_of_ceiling']:.1%} of ceiling) "
          f"roc_auc={t['roc_auc']:.4f} | val_auc={result['val_auc']:.4f} trials={result['trials']} "
          f"runtime={runtime:.0f}s -> {args.out}", flush=True)
    return result


if __name__ == "__main__":
    main()
