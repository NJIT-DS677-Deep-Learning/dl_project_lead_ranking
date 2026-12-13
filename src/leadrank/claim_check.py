"""Follow-up claim test (issue #10): TabPFN vs. XGBoost tuned only on the same labelled quotes.

    python -m leadrank.claim_check            # after the claim_check*.sbatch arrays finish

Reads experiments/results_claimcheck/<model>/n<size>_s<seed>.json and the .scores.npy next to each, for
tabpfn, xgboost_cv and xgboost at 500 and 2,000 training quotes, seeds 0-9. The test labels come from
leadrank.data, in the same test-row order as the saved scores.

Pass rule, fixed before the runs (PROGRESS_LOG, Dec 13): at each size the claim holds if the mean
TabPFN - xgboost_cv top-10% capture difference over seeds is > 0 and its 95% bootstrap interval
excludes 0. The bootstrap resamples seeds and, within each resampled seed, test quotes, 2,000 times.
Within a seed, both models are scored on the same resampled quotes, so the pairing holds. TabPFN -
xgboost (the original protocol) is reported the same way, with a one-sided sign test over seeds. ROC AUC
is exploratory.

Resampled quotes are applied as weights (how often each quote was drawn) on each model's pre-sorted
scores, so a resample costs a few vector sums instead of a sort. With every weight 1 this gives exactly
metrics.top_k_capture and roc_auc_score (ties included); tests/test_claim_check.py checks both.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

RESULTS = Path("experiments/results_claimcheck")
FIGURE = Path("report/figures/claim_check.png")
TABLE = Path("report/figures/claim_check.md")
SIZES = (500, 2000)
CLAIM, BASELINES = "tabpfn", ("xgboost_cv", "xgboost")
LABELS = {"xgboost_cv": "XGBoost tuned by CV on the training quotes only",
          "xgboost": "XGBoost tuned on the validation months (original protocol)"}
COLOURS = {"xgboost_cv": "#6a4ce2", "xgboost": "#f47230"}  # xgboost keeps its colour from plots.py
N_BOOT, ALPHA, FRAC = 2000, 0.05, 0.10
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------------------------------------------
# Weighted metrics: a bootstrap resample is a vector of counts, one per test quote
# ---------------------------------------------------------------------------------------------------

@dataclass
class Ranked:
    """One model's test scores, grouped into tied score levels from highest to lowest."""
    group: np.ndarray  # tie-group index of each quote, 0 = highest score
    n_groups: int

    @classmethod
    def of(cls, scores: np.ndarray) -> Ranked:
        _, group = np.unique(-np.asarray(scores, dtype=float), return_inverse=True)
        return cls(group=group.ravel(), n_groups=int(group.max()) + 1)

    def sums(self, w: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Total and positive weight per tie group, highest score first."""
        return (np.bincount(self.group, weights=w, minlength=self.n_groups),
                np.bincount(self.group, weights=w * y, minlength=self.n_groups))


def capture_w(r: Ranked, w: np.ndarray, y: np.ndarray, frac: float = FRAC) -> float:
    """Top-`frac` capture when quote i counts w[i] times. Ties at the cutoff are split in proportion."""
    total, pos = r.sums(w, y)
    k = np.ceil(frac * w.sum())
    cum = np.cumsum(total)
    g = int(np.searchsorted(cum, k))  # first group that reaches the cutoff
    before = cum[g - 1] if g else 0.0
    captured = pos[:g].sum() + pos[g] * (k - before) / total[g]
    return float(captured / pos.sum())


def auc_w(r: Ranked, w: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC when quote i counts w[i] times; a tied positive-negative pair counts one half."""
    total, pos = r.sums(w, y)
    neg = total - pos
    neg_below = neg.sum() - np.cumsum(neg)  # negatives with a strictly lower score
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


METRICS = {"capture": capture_w, "roc_auc": auc_w}


# ---------------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------------

def load_scores(root: Path, n_test: int) -> dict[tuple[str, int, int], np.ndarray]:
    """(model, size, seed) -> per-quote test scores, for every result that has its .scores.npy."""
    out = {}
    for model in (CLAIM, *BASELINES):
        for path in sorted((root / model).glob("n*_s*.json")):
            result = json.loads(path.read_text())
            if result["model"] != model:
                raise ValueError(f"{path} holds a {result['model']} result")
            scores = np.load(path.with_suffix(".scores.npy"))
            if scores.shape != (n_test,):
                raise ValueError(f"{path}: {scores.shape[0]} scores for {n_test} test quotes")
            out[(model, int(result["n_train"]), int(result["seed"]))] = scores.astype(float)
    return out


# ---------------------------------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------------------------------

def compare(scores: dict, y: np.ndarray, size: int, baseline: str, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """TabPFN - baseline at one size: per-seed differences, bootstrap intervals and a sign test."""
    seeds = sorted(s for (m, n, s) in scores if m == CLAIM and n == size and (baseline, size, s) in scores)
    if not seeds:
        return {"size": size, "baseline": baseline, "seeds": []}
    ranked = {(m, s): Ranked.of(scores[(m, size, s)]) for m in (CLAIM, baseline) for s in seeds}
    ones = np.ones(len(y))
    out = {"size": size, "baseline": baseline, "seeds": seeds}
    rng = np.random.default_rng(seed)
    # One shared set of resamples for both metrics: seeds drawn with replacement, then quote counts.
    seed_draws = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
    boot = {metric: np.empty(n_boot) for metric in METRICS}
    for b in range(n_boot):
        diffs = {metric: [] for metric in METRICS}
        for i in seed_draws[b]:
            w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
            s = seeds[i]
            for metric, fn in METRICS.items():
                diffs[metric].append(fn(ranked[(CLAIM, s)], w, y) - fn(ranked[(baseline, s)], w, y))
        for metric in METRICS:
            boot[metric][b] = np.mean(diffs[metric])
    for metric, fn in METRICS.items():
        per_seed = [fn(ranked[(CLAIM, s)], ones, y) - fn(ranked[(baseline, s)], ones, y) for s in seeds]
        ahead = int(sum(d > 0 for d in per_seed))
        lo, hi = np.quantile(boot[metric], [ALPHA / 2, 1 - ALPHA / 2])
        out[metric] = {
            "per_seed": per_seed,
            "mean": float(np.mean(per_seed)),
            "ci": [float(lo), float(hi)],
            "ahead": ahead,
            "sign_p": float(binomtest(ahead, len(seeds), 0.5, alternative="greater").pvalue),
        }
    c = out["capture"]
    out["holds"] = bool(c["mean"] > 0 and c["ci"][0] > 0)
    return out


def verdict(row: dict) -> str:
    if not row["seeds"]:
        return "no runs"
    if row["baseline"] != "xgboost_cv":
        return "reference"
    return "claim holds" if row["holds"] else "claim does not hold"


def table(rows: list[dict], expected_seeds: int = 10) -> str:
    lines = [
        "TabPFN minus each XGBoost, test months. Mean over seeds; 95% bootstrap interval over seeds and test",
        f"quotes ({N_BOOT:,} resamples); one-sided sign test over seeds. The pass rule applies to top-10% capture",
        "against `xgboost_cv`; ROC AUC is exploratory.", "",
        "| Quotes | Against | Seeds | Capture: mean [95% CI] | Seeds ahead (p) | ROC AUC: mean [95% CI] | Verdict |",
        "|---:|---|---:|---|---|---|---|",
    ]
    for r in rows:
        if not r["seeds"]:
            lines.append(f"| {r['size']:,} | `{r['baseline']}` | 0 | — | — | — | no runs |")
            continue
        c, a = r["capture"], r["roc_auc"]
        n = len(r["seeds"])
        flag = "" if n == expected_seeds else f" (of {expected_seeds})"
        lines.append(
            f"| {r['size']:,} | `{r['baseline']}` | {n}{flag} "
            f"| {c['mean']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | {c['ahead']} of {n} (p = {c['sign_p']:.3f}) "
            f"| {a['mean']:+.4f} [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] | {verdict(r)} |")
    return "\n".join(lines) + "\n"


def figure(rows: list[dict], out: Path) -> None:
    """Per-seed differences and the mean with its 95% interval, for capture and ROC AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=200)
    offsets = {"xgboost_cv": -0.17, "xgboost": 0.17}
    for ax, (metric, name) in zip(axes, [("capture", "top-10% capture"), ("roc_auc", "ROC AUC")]):
        ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
        for r in rows:
            if not r["seeds"]:
                continue
            x = SIZES.index(r["size"]) + offsets[r["baseline"]]
            m, colour = r[metric], COLOURS[r["baseline"]]
            jitter = np.linspace(-0.06, 0.06, len(m["per_seed"]))
            ax.scatter(x + jitter, m["per_seed"], s=14, color=colour, alpha=0.45, linewidth=0, zorder=2)
            ax.errorbar(x, m["mean"], yerr=[[m["mean"] - m["ci"][0]], [m["ci"][1] - m["mean"]]], fmt="o",
                        color=colour, markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                        elinewidth=2, capsize=4, zorder=3,
                        label=LABELS[r["baseline"]] if r["size"] == SIZES[0] else None)
        ax.set_xticks(range(len(SIZES)), [f"{n:,} quotes" for n in SIZES])
        ax.set_xlim(-0.6, len(SIZES) - 0.4)
        ax.set_ylabel(f"TabPFN − XGBoost, {name}", color=TEXT_2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
        ax.tick_params(colors=TEXT_2, length=3)
        ax.text(0.985, 0.985, "TabPFN ahead ↑", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.suptitle("Follow-up claim test: mean over seeds with 95% bootstrap interval; dots are seeds",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main(argv=None) -> list[dict]:
    from leadrank import data
    from leadrank.run import default_raw_path

    p = argparse.ArgumentParser(prog="python -m leadrank.claim_check", description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--data", type=Path, default=default_raw_path())
    p.add_argument("--figure", type=Path, default=FIGURE)
    p.add_argument("--table", type=Path, default=TABLE)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args(argv)

    df, _ = data.load(args.data)
    y = df.loc[df[data.SPLIT] == "test", data.LABEL].to_numpy(dtype=float)
    scores = load_scores(args.results, len(y))
    rows = [compare(scores, y, size, baseline, n_boot=args.n_boot) for size in SIZES for baseline in BASELINES]
    text = table(rows)
    print(text)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(text, encoding="utf-8", newline="\n")
    (args.results / "claim_check.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    figure(rows, args.figure)
    print(f"wrote {args.table}, {args.figure} and {args.results / 'claim_check.json'}")
    return rows


if __name__ == "__main__":
    main()
