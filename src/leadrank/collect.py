"""Gather every result JSON into experiments/results/summary.csv, one row per run.

    python -m leadrank.collect

Also lists the sweep runs still missing for each model that has any results,
which is the rerun list after the Wulver arrays finish.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

RESULTS = Path("experiments/results")
CONFIG = Path("experiments/config.yaml")
SIZES, SEEDS = [500, 2000, 10000, 50000], [0, 1, 2]  # used when config.yaml doesn't list them
COLUMNS = [
    "model", "n_train", "full", "seed",
    "capture", "capture_of_ceiling", "roc_auc", "log_loss", "val_auc",
    "trials", "runtime_s", "peak_gpu_gib", "slurm_job_id", "host", "git_commit", "params", "file",
]


def load_results(root: Path = RESULTS) -> pd.DataFrame:
    """One row per experiments/results/<model>/*.json, test metrics flattened into columns."""
    rows = []
    for path in sorted(root.glob("*/*.json")):
        result = json.loads(path.read_text())
        if result["model"] != path.parent.name:
            raise ValueError(f"{path} holds results for {result['model']!r}")
        row = {k: v for k, v in result.items() if k not in ("test", "params")}
        row.update(result["test"])
        row["params"] = json.dumps(result.get("params", {}), sort_keys=True)
        row["file"] = path.relative_to(root).as_posix()
        rows.append(row)
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    return df.sort_values(["model", "full", "n_train", "seed"], ignore_index=True)


def sweep_grid(config: Path = CONFIG) -> tuple[list[int], list[int]]:
    cfg = yaml.safe_load(config.read_text()) if config.exists() else None
    cfg = cfg or {}
    return list(cfg.get("sizes", SIZES)), list(cfg.get("seeds", SEEDS))


def missing_runs(df: pd.DataFrame, sizes: list[int], seeds: list[int]) -> dict[str, list[str]]:
    """Sweep files not there yet, per model with at least one sweep result."""
    sweep = df[~df["full"].astype(bool)]
    done = set(sweep["file"])
    return {
        model: missing
        for model in sorted(sweep["model"].unique())
        if (missing := [f"n{n}_s{s}" for n in sizes for s in seeds if f"{model}/n{n}_s{s}.json" not in done])
    }


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(prog="python -m leadrank.collect", description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args(argv)

    df = load_results(args.results)
    if df.empty:
        raise SystemExit(f"no result files under {args.results}/<model>/")
    out = args.results / "summary.csv"
    df.to_csv(out, index=False)
    counts = df.groupby(["model", "full"]).size().unstack(fill_value=0)
    counts.columns = ["sweep" if not c else "replication" for c in counts.columns]
    print(f"{len(df)} runs -> {out}\n{counts.to_string()}")
    for model, missing in missing_runs(df, *sweep_grid(args.config)).items():
        print(f"missing {model}: {' '.join(missing)}")
    return df


if __name__ == "__main__":
    main()
