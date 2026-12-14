# Progress log

One dated entry per handoff: what was built, how it was checked, and who is unblocked. Newest first.
The plan itself is in [WORK_PLAN.md](WORK_PLAN.md).

---

## Sun Dec 13 — follow-up claim test: result (Nikunj)

**Issue:** #10. **Branch:** `feat/claim-check-tabpfn`. The design and pass rule are in the entry below,
committed (`c39ddb8`) before any job of the test ran.

### Run

- **TabPFN:** 20 runs on `nk784` from `298ea34`, all exit code 0, at 500 and 2,000 quotes with seeds 0–9.
  - TabPFN-3.5 weights downloaded once on the login node, after the licence was accepted.
  - Smoke task first (500 quotes, seed 0), then the other 19 behind it.
- **XGBoost:** the 40 `xgboost` and `xgboost_cv` runs were already merged in #11.
- **Reproducibility:** the TabPFN reruns match the sweep's seeds 0–2 on capture to five decimals, and on
  ROC AUC to within 0.0002.

### Result (`python -m leadrank.claim_check`, 2,000 bootstrap resamples)

| Quotes | Against | TabPFN − XGBoost, capture: mean [95% CI] | Seeds ahead (sign p) | ROC AUC: mean [95% CI] | Verdict |
|---:|---|---|---|---|---|
| 500 | `xgboost_cv` | +0.0121 [−0.0098, +0.0274] | 9 of 10 (0.011) | +0.0182 [+0.0123, +0.0234] | **pass rule not met** |
| 500 | `xgboost` | +0.0062 [−0.0134, +0.0188] | 8 of 10 (0.055) | +0.0134 [+0.0089, +0.0166] | reference |
| 2,000 | `xgboost_cv` | +0.0019 [−0.0006, +0.0049] | 7 of 10 (0.172) | +0.0118 [+0.0099, +0.0138] | **pass rule not met** |
| 2,000 | `xgboost` | +0.0000 [−0.0027, +0.0033] | 4 of 10 (0.828) | +0.0094 [+0.0081, +0.0109] | reference |

- **The pass rule is not met at either size.** The claim fails on its own follow-up test too.
- **One seed drives the 500-quote interval.** On seed 5, TabPFN's top-10% capture is 0.390, against
  0.457 for `xgboost_cv`, while their ROC AUC differs by only −0.0002. Every other seed has TabPFN ahead.
- **At 2,000 quotes, more seeds give a tie with the original XGBoost.** The sweep's 3 seeds had
  XGBoost ahead on all three.
- **ROC AUC (exploratory):** TabPFN is ahead with intervals clear of 0 at both sizes.
- **Written up:** `report/figures/claim_check.png`, `report/figures/claim_check.md` and
  `experiments/results_claimcheck/claim_check.json`. Section E is updated with this result, and the PDF
  rebuilt.

---

## Sun Dec 13 — follow-up claim test: design, fixed before any run (Nikunj)

**Issue:** #10. **Branch:** `feat/claim-check`. This entry is committed before any Wulver job of the test,
so the design and the pass rule are on record before the results exist.

### Why

In the sweep, XGBoost chose its settings and stopped early on 20,138 labelled validation quotes that
TabPFN never used. A business with 500 labelled quotes wouldn't have them. Three seeds also can't give
a significant result (3 of 3 wins is a one-sided sign-test p of 0.125).

### Design

| | Setup |
|---|---|
| Labelled data | 500 or 2,000 quotes from `data.training_subset(df, n, seed)`; seeds 0–2 are the sweep's rows |
| TabPFN | Unchanged: all 500 or 2,000 quotes as context, no tuning |
| `xgboost_cv` (new) | The 30 configurations of `xgboost` (same sampler, seed stream and `min_child_weight` cap). Each is scored by stratified 5-fold CV inside the training quotes, with early stopping in each fold on its held-out part. The best mean fold ROC AUC wins, then a refit on all training quotes with the mean best tree count. Validation labels are read only to report `val_auc` |
| `xgboost` | The original protocol, unchanged |
| Seeds | 0–9 |
| Primary metric | Top-10% capture on the test months; ROC AUC exploratory |
| **Pass rule** | At each size, the claim holds if the mean TabPFN − `xgboost_cv` capture difference is > 0 **and** its 95% bootstrap interval excludes 0. The bootstrap resamples seeds and, within each, test quotes (2,000 resamples, the same quotes for both models in a seed). TabPFN − `xgboost` is reported the same way, with a one-sided sign test over the 10 seeds |

This test was designed after seeing the sweep, so section E reports it as a **follow-up experiment**,
next to (not instead of) the verdict on the claim as fixed in advance.

### Built

| File | What it does |
|---|---|
| `src/leadrank/models/xgboost_model.py` | `fit_cv`, registered as `xgboost_cv` (`_lazy` now takes a function name) |
| `experiments/config.yaml` | `xgboost_cv: {n_trials: 30, folds: 5}` |
| `experiments/wulver/claim_check.sbatch`, `claim_check_cpu.sbatch` | 20-task arrays (2 sizes × 10 seeds) writing to `experiments/results_claimcheck/` |
| `src/leadrank/claim_check.py` | Per-seed differences, the bootstrap intervals, sign tests and a verdict per size; writes `report/figures/claim_check.png` and `claim_check.md` |

### Checked

- **Tests:** `tests/test_claim_check.py` and the new `xgboost_cv` test, with the data, runner and
  Irteza's model tests: 25 passed, 1 skipped (TabPFN weights).
  - The weighted capture and ROC AUC used by the bootstrap equal `metrics.top_k_capture` and
    `roc_auc_score` exactly, ties included, for unit weights and for an explicit resample.
  - `xgboost_cv`'s settings and test predictions are identical when the validation labels are
    shuffled, so it never reads them.
- **Real data, laptop:** `xgboost_cv` at 500 quotes, seed 0, ran end to end through the runner with 3
  configurations × 5 folds.

---

## Sat Dec 12 — report sections A and B, demo notebook, README "How to run" (Irteza)

**Branch:** `feat/report-a-b`. #5 (Nikunj's results and plots) was reviewed and merged first, so every
PR is now on main.

### Built

| File | What it is |
|---|---|
| `report/sections/A.md` | The problem, data and TabReD split, TabPFN, the claim and how it is tested. Covers TabPFN-3.5; the description follows the TabPFN v2 paper |
| `report/sections/B.md` | Tuned XGBoost and its search space, the other five models and their budgets, and a fairness section |
| `demo/demo.ipynb` | Results from `summary.csv` (no data needed), the seed-by-seed claim table, the figures, the `Field7` shift and a live 500-quote XGBoost run. Saved with outputs |
| `README.md` | "How to run" filled in: data, one run, TabPFN weights, Wulver, collect/plots/tests. The capture ceiling corrected from "about 0.53" to 0.518 |

### Checked

- Every code cell of the demo ran from `demo/` on the laptop with the data present (Python 3.12,
  `uv sync --frozen`):
  - 81 runs loaded;
  - the paired table matches the Dec 11 entry;
  - `Field7 = 2` is 0.05% of training, 0.14% of validation and 20.96% of test;
  - the live 5-trial XGBoost at 500 rows scored capture 0.445 and ROC AUC 0.914.
- The numbers in A and B were checked against the data and the code.

### For section E (call)

- **Validation data:** B's fairness section notes that XGBoost and the neural models use the 20,138
  labelled validation quotes for early stopping and model selection, which a business with 500 labelled
  quotes would not have. The bias runs against the claim. Decide how E frames it.

---

## Fri Dec 11 — XGBoost, TabPFN and transductive sweeps finished on Wulver (Irteza)

**Branch:** `feat/irteza-models`. Results are in `experiments/results/<model>/` and
`experiments/results/summary.csv` (from `python -m leadrank.collect`).

### Run

All 43 jobs from commit `6909e30` completed with exit code 0 on Dec 10–11:
- a smoke task per model, with each sweep held behind its smoke task (`--dependency=afterok`)
- XGBoost, TabPFN and transductive sweeps: 4 sizes × 3 seeds each
- XGBoost full-data replication: 3 seeds

| Run | Longest task |
|---|---|
| XGBoost sweep (8 CPUs) | 27 min at 50,000 rows |
| XGBoost full-data replication (16 CPUs) | 43 min |
| TabPFN sweep (MIG 10 GB) | 10 min at 50,000 rows |
| Transductive sweep (MIG 10 GB) | 3 min |

### Results, test months (mean ± std over seeds 0–2)

Top-10% capture; the ceiling is 0.518:

| Rows | TabPFN | XGBoost | Transductive |
|---|---|---|---|
| 500 | 0.481 ± 0.028 | 0.472 ± 0.021 | 0.272 ± 0.009 |
| 2,000 | 0.504 ± 0.001 | 0.508 ± 0.002 | 0.389 ± 0.002 |
| 10,000 | 0.510 ± 0.001 | 0.514 ± 0.001 | 0.496 ± 0.010 |
| 50,000 | 0.513 ± 0.001 | 0.515 ± 0.000 | 0.510 ± 0.004 |
| full (224,320) | — | 0.516 ± 0.000 | — |

ROC AUC:

| Rows | TabPFN | XGBoost | Transductive |
|---|---|---|---|
| 500 | 0.937 ± 0.004 | 0.920 ± 0.003 | 0.762 ± 0.013 |
| 2,000 | 0.951 ± 0.001 | 0.943 ± 0.000 | 0.855 ± 0.004 |
| 10,000 | 0.956 ± 0.001 | 0.951 ± 0.000 | 0.920 ± 0.011 |
| 50,000 | 0.959 ± 0.000 | 0.955 ± 0.001 | 0.937 ± 0.008 |
| full (224,320) | — | 0.960 ± 0.001 | — |

**Seed by seed:** for each seed both models train on the same rows, so the seeds pair up.
- **Capture:** TabPFN beats XGBoost on all 3 seeds at 500 rows (+0.001, +0.013, +0.011). It loses on
  all 3 at 2,000 (−0.001, −0.002, −0.007), and at 10,000 and 50,000.
- **ROC AUC:** TabPFN beats XGBoost on 12 of 12 pairs, by +0.016 to +0.018 at 500 and +0.003 to
  +0.005 at 50,000.

### What this says about the claim

- **The claim is not supported at 2,000 rows** on its own metric (top-10% capture): XGBoost is ahead
  on every seed.
- **At 500 rows** TabPFN is ahead on every seed, but three pairs are too few to call it shown. A sign
  test on 3 of 3 gives one-sided p = 0.125.
- **Separately, TabPFN ranks better overall** (ROC AUC) at every size tested. The top-10% metric is
  close to its ceiling from 2,000 rows on, so it can't show that.
- **The full-data XGBoost replication** reaches 0.960 ROC AUC. Check this against TabReD's Homesite
  table for section B.
- **How to frame this in section E is open.** For the Friday call: the claim's metric was fixed
  before the runs, so anything else (ROC AUC, a tighter cut) has to be reported as exploratory.
- **Limit:** per-quote test scores were not saved, so there are no bootstrap intervals on the test
  set. Saving them would need a rerun of the 500 and 2,000 tasks (about 20 minutes).

---

## Thu Dec 10 — XGBoost, TabPFN, transductive transformer; Wulver checks (Irteza)

**Branch:** `feat/irteza-models`, built on `feat/data-interface` (#3) with `feat/runner` (#1) merged in,
so it runs on Wulver before those merge.

### Built

| File | What it does |
|---|---|
| `src/leadrank/models/xgboost_model.py` | Random search, 30 configurations by default, early stopping on validation, native categorical splits, `min_child_weight` capped by training size |
| `src/leadrank/models/tabpfn_model.py` | TabPFN with default settings and no tuning; the training subset is the context |
| `src/leadrank/models/transductive.py` | Assignment 3 transductive transformer. The unlabeled half of each training set comes from validation features (never labels). Test rows are seen only at scoring time |
| `src/leadrank/models/__init__.py` | Registry slots filled with lazy imports (`_lazy("module")`), so a logreg job never imports torch or TabPFN |
| `tests/test_irteza_models.py` | Each model on a small synthetic table, including a category code never seen in training |

**Nikunj:** register logreg and MLP the same way: `"logreg": _lazy("logreg")`, `"mlp": _lazy("mlp")`.

### Checked

- **Tests:** 16 passed, 2 skipped. The skips are TabPFN, which needs its weights, and the real-data
  split test.
- **Through the runner on real data**, at seed 0. These are laptop smoke checks:

  | Model | Rows | Trials | Test capture | Of ceiling | Test AUC | Val AUC | Time |
  |---|---|---|---|---|---|---|---|
  | xgboost | 500 | 30 | 0.445 | 85.9% | 0.914 | 0.908 | 204 s |
  | xgboost | 2,000 | 30 | 0.506 | 97.8% | 0.942 | 0.937 | 223 s |
  | transductive | 500 | 2 | 0.252 | 48.6% | 0.739 | 0.751 | 25 s |

- **Wulver, account ia393:**
  - Environment built with `uv sync`: torch 2.15 with CUDA, tabpfn 9.2.0, xgboost 3.4.1, optuna 5.0.0.
  - `python -m leadrank.data` printed TabReD's exact split counts.
  - The environment check passed on a MIG 2g.10gb slice.
- **TabPFN memory test on Wulver** (TabPFN-3.5, default settings, seed 0, validation months):

  | Rows | Val AUC | Peak GPU | Time |
  |---|---|---|---|
  | 2,000 | 0.946 | 6.9 GiB | 63 s |
  | 10,000 | 0.951 | 7.0 GiB | 81 s |
  | 50,000 | 0.954 | 7.3 GiB | 261 s |

  Every size fits in the 10 GB slice, so the TabPFN sweep keeps all four sizes.

### Things worth knowing

- **TabPFN-3.5 weights need a licence.** They're downloaded only after the licence is accepted on
  ux.priorlabs.ai, plus a `TABPFN_TOKEN` (set in `~/.bashrc`, never in the repo). TabPFN 9.2.0 gives
  the same error for "no token" and for "licence not accepted".
- **Job scripts can start in the wrong folder.** The scripts use `#!/bin/bash -l` and a relative
  `.venv` path, so any `cd` in `~/.bash_profile` moves the job out of the repo before it activates the
  environment. Irteza fixed his own profile. Suggestion for #1: add `cd "$SLURM_SUBMIT_DIR"` near the
  top of each `.sbatch`.
- **The headline metric is close to saturated.** At 2,000 rows XGBoost already reaches 97.8% of the
  top-10% capture ceiling (19% of quotes convert, so the top 10% can hold at most about 52% of
  converters). Differences between models at the top will be small, so section E should also report
  ROC AUC.

### Unblocked for Nikunj

The same steps as Dec 8. #3 still needs your review. The XGBoost, TabPFN and transductive sweeps are
running from this branch on Irteza's account.

---

## Tue Dec 8 — data module, model interface, sweep config (Irteza)

**Branch:** `feat/data-interface`

### Built

| File | What it does |
|---|---|
| `src/leadrank/data.py` | `load(raw_path) -> (df, spec)` with TabReD's Homesite preprocessing and time split; `FeatureSpec`; `training_subset(df, size, seed)`; parquet cache at `data/processed/homesite.parquet` with a JSON sidecar (spec, counts, category codes) |
| `src/leadrank/models/__init__.py` | `Fitted` dataclass and `REGISTRY`, one empty slot per model |
| `experiments/config.yaml` | `sizes`, `seeds`, and `models: {name: {n_trials: N}}` |
| `tests/test_data.py` | Preprocessing, split, category codes, subsets, cache round trip, interface; real split counts when the data is present |

Details worth knowing:
- `load` fails unless the split counts equal TabReD's.
- Cache writes go to a temporary file and are renamed, so concurrent array tasks never read half a file.
  Still, build the cache once before submitting a sweep: `python -m leadrank.data --data data/raw/train.csv`.
- The cache is rebuilt automatically if the raw file changes or `PREP_VERSION` is bumped.
- Categorical columns hold integer codes as float32, NaN for missing. Codes are learned on the training
  window only; rare (under 1%) and unseen categories share one "other" code.
- `Fitted.trials` accepts a count or a list of per-configuration records, matching both PRs.

### Checked

- **Real data:** 224,320 / 20,138 / 16,295 rows and 42,349 / 3,397 / 3,148 positives, exactly TabReD's.
  299 features: 253 numeric, 23 binary, 23 categorical. Cache build about 8 s, cached load 0.1 s.
- **Tests:** `tests/test_data.py` 5 passed, 1 skipped (the real-data test, which skips without the data).
- **Integration with #1 and #2:** merged locally with `feat/runner` and `feat/logreg-mlp`; no conflicts.
  Data and runner tests together: 13 passed, 1 skipped.
- **End to end on real data:** `python -m leadrank.run --model logreg` at seed 0, then `leadrank.collect`:

  | Rows | Test capture (top 10%) | Of ceiling | Test ROC AUC | Val ROC AUC |
  |---|---|---|---|---|
  | 500 | 0.327 | 63.1% | 0.835 | 0.833 |
  | 2,000 | 0.460 | 88.9% | 0.914 | 0.906 |

  These were smoke checks on a laptop, not sweep results.
- **Not run here:** the MLP and Nikunj's `tests/test_models.py` (the laptop environment has no Optuna).
  They run on Wulver.

### Unblocked for Nikunj, in order

1. Review and merge `feat/data-interface`.
2. Rebase `feat/logreg-mlp` on main and fill `REGISTRY["logreg"]` and `REGISTRY["mlp"]`.
3. On Wulver: `python -m leadrank.data` once, then the smoke task for each model, then the MLP replication.
4. FT-Transformer on the same interface, then its replication job.

### Still on Irteza

- Review #1 and #2.
- Wulver data upload and environment check; TabPFN weights, licence and memory test.
- XGBoost, TabPFN and the transductive transformer, and their registry entries.
