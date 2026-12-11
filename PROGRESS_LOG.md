# Progress log

One dated entry per handoff: what was built, how it was checked, and who is unblocked. Newest first.
The plan itself is in [WORK_PLAN.md](WORK_PLAN.md).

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
