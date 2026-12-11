# Progress log

One dated entry per handoff: what was built, how it was checked, and who is unblocked. Newest first.
The plan itself is in [WORK_PLAN.md](WORK_PLAN.md).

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
