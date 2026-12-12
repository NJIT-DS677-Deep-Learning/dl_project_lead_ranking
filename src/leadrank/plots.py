"""Figures and the results table for sections C-E, from experiments/results/summary.csv.

    python -m leadrank.collect      # first: every result JSON -> summary.csv
    python -m leadrank.plots        # then: report/figures/*.png and results_table.md

- capture_vs_size.png: top-10% capture on the test months against training rows (log scale), mean and
  sample sd over seeds per model, with the capture ceiling as a dashed line.
- auc_vs_size.png: the same for test ROC AUC.
- claim_paired_diff.png: TabPFN minus XGBoost per seed (both train on the same rows for a seed), for
  capture and ROC AUC: the comparison the claim makes.
- results_table.md: mean ± sd per model and size, for capture and ROC AUC.

Each model keeps one colour and marker in every figure. Colours are the first six slots of the
dataviz reference palette in its fixed order; markers are a second cue, since four of the colours sit
below 3:1 contrast on white.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SUMMARY = Path("experiments/results/summary.csv")
FIGURES = Path("report/figures")
FULL_ROWS = 224_320  # the whole training window; full-data runs sit here on the x-axis
CLAIM_MAX_ROWS = 2_000

# model -> (label, colour, marker). Order is the legend order.
MODELS = {
    "tabpfn": ("TabPFN", "#257de0", "o"),
    "xgboost": ("XGBoost (tuned)", "#f47230", "s"),
    "transductive": ("Transductive transformer", "#00b894", "^"),
    "logreg": ("Logistic regression", "#f2a600", "D"),
    "mlp": ("MLP", "#ee7fac", "v"),
    "ft_transformer": ("FT-Transformer", "#008a17", "X"),
}
TEXT, TEXT_2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
SIZES = [500, 2_000, 10_000, 50_000, FULL_ROWS]
SIZE_LABELS = ["500", "2,000", "10,000", "50,000", f"full\n{FULL_ROWS:,}"]
METRICS = {"capture": "Top-10% capture (test months)", "roc_auc": "ROC AUC (test months)"}
DODGE = 0.012  # log10 offset between neighbouring models, so error bars at one size don't overlap


def load(path: Path = SUMMARY) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["rows"] = np.where(df["full"], FULL_ROWS, df["n_train"])
    return df[df["model"].isin(MODELS)]


def stats(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean, sample sd and seed count per (model, rows)."""
    g = df.groupby(["model", "rows"])[metric]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index()


def ceiling(df: pd.DataFrame) -> float:
    """Best possible top-10% capture: the share of converters that fit in the top 10% of test quotes."""
    values = (df["capture"] / df["capture_of_ceiling"]).round(6).unique()
    assert len(values) == 1, f"the test set should have one ceiling, got {values}"
    return float(values[0])


def style_axis(ax, ylabel: str) -> None:
    ax.set_xscale("log")
    ax.set_xticks(SIZES, SIZE_LABELS)
    ax.minorticks_off()
    ax.set_xlim(330, FULL_ROWS * 1.6)
    ax.set_xlabel("Labelled training quotes (log scale)", color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, length=3)


def shade_claim(ax) -> None:
    """The training sizes the claim is about."""
    ax.axvspan(330, CLAIM_MAX_ROWS * 1.25, color=BAND, zorder=0, linewidth=0)
    ax.text(0.012, 0.985, f"claim: ≤ {CLAIM_MAX_ROWS:,} rows", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=TEXT_2)


def size_plot(df: pd.DataFrame, metric: str, out: Path) -> None:
    s = stats(df, metric)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    shade_claim(ax)
    if metric == "capture":
        top = ceiling(df)
        ax.axhline(top, color=TEXT_2, linestyle=(0, (5, 4)), linewidth=1.2, zorder=1)
        ax.text(FULL_ROWS * 1.5, top + 0.003, f"ceiling {top:.3f}", ha="right", va="bottom",
                fontsize=8.5, color=TEXT_2)
    for i, (model, (label, colour, marker)) in enumerate(MODELS.items()):
        m = s[s["model"] == model].sort_values("rows")
        if m.empty:
            continue
        x = m["rows"] * 10 ** (DODGE * (i - (len(MODELS) - 1) / 2))
        ax.errorbar(x, m["mean"], yerr=m["sd"].fillna(0), color=colour, marker=marker,
                    markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, linewidth=2,
                    elinewidth=1.2, capsize=3, label=label, zorder=3)
    style_axis(ax, METRICS[metric])
    if metric == "capture":
        ax.set_ylim(top=top + 0.022)  # room above the ceiling for the labels
    ax.set_title(f"{METRICS[metric].split(' (')[0]} vs. training size, mean ± sd over 3 seeds",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def paired(df: pd.DataFrame, metric: str, a: str = "tabpfn", b: str = "xgboost") -> pd.DataFrame:
    """a minus b per (rows, seed). For a given seed both models train on the same subset."""
    wide = df[df["model"].isin([a, b]) & ~df["full"]].pivot_table(index=["rows", "seed"], columns="model",
                                                                    values=metric)
    return (wide[a] - wide[b]).rename("diff").reset_index().dropna()


def claim_plot(df: pd.DataFrame, out: Path) -> None:
    """Small multiples, each with its own y-axis: TabPFN - XGBoost per seed, capture and ROC AUC."""
    colour = MODELS["tabpfn"][1]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), dpi=200)
    for ax, metric in zip(axes, METRICS):
        d = paired(df, metric)
        ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
        shade_claim(ax)
        ax.scatter(d["rows"], d["diff"], s=26, color=colour, edgecolor="white", linewidth=0.8, zorder=3,
                   label="one seed")
        mean = d.groupby("rows")["diff"].mean()
        ax.plot(mean.index, mean.values, color=colour, linewidth=2, zorder=2, label="mean of seeds")
        style_axis(ax, f"TabPFN − XGBoost, {METRICS[metric].split(' (')[0]}")
        ax.set_xticks(SIZES[:-1], SIZE_LABELS[:-1])
        ax.set_xlim(330, 80_000)
        lim = max(abs(d["diff"]).max() * 1.25, 0.005)
        ax.set_ylim(-lim, lim)
        ax.text(0.985, 0.985, "TabPFN ahead ↑", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=TEXT_2)
        ax.text(0.985, 0.015, "XGBoost ahead ↓", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, color=TEXT_2)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.suptitle("The claim's comparison, seed by seed (same training rows per seed)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def table(df: pd.DataFrame) -> str:
    """Markdown: one table per metric, a row per model, a column per size, mean ± sd (best mean in bold)."""
    lines = []
    for metric, title in METRICS.items():
        s = stats(df, metric)
        best = s.groupby("rows")["mean"].max()
        lines += [f"**{title}**, mean ± sd over seeds (n = 3 unless marked)", "",
                  "| Model | " + " | ".join(lbl.replace("\n", " ") for lbl in SIZE_LABELS) + " |",
                  "|---|" + "---:|" * len(SIZES)]
        for model, (label, _, _) in MODELS.items():
            cells = []
            for rows in SIZES:
                r = s[(s["model"] == model) & (s["rows"] == rows)]
                if r.empty:
                    cells.append("—")
                    continue
                r = r.iloc[0]
                text = f"{r['mean']:.3f} ± {0 if np.isnan(r['sd']) else r['sd']:.3f}"
                text = f"**{text}**" if np.isclose(r["mean"], best[rows]) else text
                cells.append(text + ("" if r["n"] == 3 else f" (n = {int(r['n'])})"))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    top = ceiling(df)
    lines.append(f"The top-10% capture ceiling on the test months is {top:.3f}: only that share of "
                 "converters fits in the top 10% of quotes. Full-data runs are the replications; "
                 "TabPFN, the transductive transformer and logistic regression have none.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m leadrank.plots", description=__doc__.splitlines()[0])
    p.add_argument("--summary", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args(argv)
    df = load(args.summary)
    args.out.mkdir(parents=True, exist_ok=True)
    size_plot(df, "capture", args.out / "capture_vs_size.png")
    size_plot(df, "roc_auc", args.out / "auc_vs_size.png")
    claim_plot(df, args.out / "claim_paired_diff.png")
    (args.out / "results_table.md").write_text(table(df), encoding="utf-8", newline="\n")
    print(f"wrote {args.out}/capture_vs_size.png, auc_vs_size.png, claim_paired_diff.png, results_table.md")


if __name__ == "__main__":
    main()
