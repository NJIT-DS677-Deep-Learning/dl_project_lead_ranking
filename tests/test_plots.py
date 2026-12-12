"""leadrank.plots on a small fake summary.csv: every figure and the table get written."""
import numpy as np
import pandas as pd

from leadrank import plots


def fake_summary(path):
    rows = []
    for model in ("tabpfn", "xgboost", "mlp"):
        for n in (500, 2000, 10000, 50000, None):
            if n is None and model == "tabpfn":
                continue  # no full-data TabPFN run
            for seed in range(3):
                capture = 0.40 + 0.02 * seed + (0.01 if model == "tabpfn" else 0)
                rows.append({"model": model, "n_train": n or plots.FULL_ROWS, "full": n is None, "seed": seed,
                             "capture": capture, "capture_of_ceiling": capture / 0.518,
                             "roc_auc": 0.90 + 0.01 * seed})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_plots_write_figures_and_table(tmp_path):
    summary = tmp_path / "summary.csv"
    fake_summary(summary)
    plots.main(["--summary", str(summary), "--out", str(tmp_path / "figures")])
    for name in ("capture_vs_size.png", "auc_vs_size.png", "claim_paired_diff.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 10_000
    table = (tmp_path / "figures" / "results_table.md").read_text(encoding="utf-8")
    assert "| TabPFN |" in table and "| MLP |" in table and "ceiling on the test months is 0.518" in table


def test_paired_difference_matches_seeds(tmp_path):
    summary = tmp_path / "summary.csv"
    fake_summary(summary)
    d = plots.paired(plots.load(summary), "capture")
    assert len(d) == 4 * 3 and np.allclose(d["diff"], 0.01)  # sweep sizes only, one row per seed
