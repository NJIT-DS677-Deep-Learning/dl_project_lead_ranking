# Work plan: Milestone 3 (due Sunday, December 13)

Irteza Alif (`stayzen2000`, Wulver `ia393`) · Nikunj Nileshkumar Kantaria (`techy-Nik`, Wulver `nk784`)

This file is the single reference for who does what until submission. If something here changes, change
it here in a pull request so we both see it.

**Claim (unchanged):** with 2,000 or fewer labelled quotes, TabPFN captures more converting customers in
the top 10% of the ranked list than a tuned XGBoost on TabReD's Homesite time-based split.

**Everything runs on Wulver.** Laptops are for writing code and running tiny smoke tests only. Every
reported number comes from a Wulver job, and its log is committed under `experiments/wulver/logs/`.

---

## 1. Who owns what

| | Irteza | Nikunj |
|---|---|---|
| Wulver setup | Clone, environment, data, GitHub push access, `env_check` on `ia393` | Data and GitHub push access on `nk784` (environment check already passed) |
| Shared code | `leadrank.data` (load, TabReD split, subsets), model interface and registry, `experiments/config.yaml` | `leadrank.run` (entry point), `leadrank.collect`, `sweep_cpu.sbatch`, `replicate.sbatch`, `replicate_cpu.sbatch` |
| Models | Tuned XGBoost, TabPFN, transductive transformer | Logistic regression, MLP, FT-Transformer |
| Replication (component C) | XGBoost, full data, vs. 0.9601 | MLP vs. 0.9500, FT-Transformer vs. 0.9622 |
| Sweep (component D) | 3 models × 4 sizes × 3 seeds = 36 runs on `ia393` | 3 models × 4 sizes × 3 seeds = 36 runs on `nk784` |
| Analysis | Did the claim hold; TabPFN vs. transductive transformer (what pretraining adds) | Results table, seed variance, capture-vs-size plots |
| Report | A. Model and claim · B. Baseline | C. Replication anchor · D. Perturbation study |
| Together | E. Analysis and outlook, written on a call | |
| Final deliverable | `demo/` notebook, compiled report PDF | Video assembly (each of us presents our own sections) |
| Estimate | about 41 hours | about 40 hours |

**Working rules**
- Work on a branch (`feat/<thing>`), open a pull request, and the other person reviews it. Nobody merges
  their own pull request. Review within 12 hours; if the other person is unavailable, say so and merge.
- At least one meaningful commit each in the week of December 7 and again by December 13. The commit
  history is graded.
- Never commit data: `data/` is git-ignored. Results (`.json`, `.csv`), logs and figures are committed.
- End of each day: a short status message in our group chat. What's done, what's blocked, what's next.

---

## 2. Shared contract (agreed by Saturday, December 5)

Both of us code against this from day one, so neither waits on the other. Irteza's data pull request
makes it real; until then, Nikunj can stub it.

### Data: `src/leadrank/data.py` (Irteza)

- `load(raw_path) -> (df, spec)`: reads Kaggle `train.csv` (or the zip), applies the TabReD Homesite
  preprocessing, and adds a `split` column with `train` / `val` / `test`.
  - Drop `QuoteNumber`; parse `Original_Quote_Date`; add day of week, day of month, day of year and month
    as numeric features.
  - In columns ending in `A` or `B`, `-1` means missing. Drop columns that are entirely missing.
  - A column with exactly two values (missing counts as a value) is binary: N/Y becomes 0/1.
  - Other text columns are categorical, with categories under 1% of the training window grouped into one
    "other" code. All remaining columns are numeric.
  - Category frequencies are counted on the training window only, so the test months don't leak into the
    encoding. (TabReD counts over all rows; we note this difference in section C.)
- Split: train before February 2015, validation February–March 2015, test April–May 2015.
- `load` fails loudly unless the counts match exactly:

  | Split | Rows | Positives |
  |---|---|---|
  | train | 224,320 | 42,349 |
  | val | 20,138 | 3,397 |
  | test | 16,295 | 3,148 |

- `spec` is a `FeatureSpec` with three lists of column names: `numeric`, `binary`, `categorical`.
- The prepared table is cached at `data/processed/homesite.parquet` so jobs don't re-parse the CSV.
- `training_subset(df, size, seed)`: `size` rows drawn at random without replacement from the whole
  training window, a fresh draw per seed. `size=None` means the full training window. Validation and
  test never change.

### Model interface: `src/leadrank/models/` (Irteza sets it up, each owner adds their models)

Every model is one function with the same signature, registered by name:

```python
fit(train: pd.DataFrame, val: pd.DataFrame, spec: FeatureSpec, seed: int, cfg: dict) -> Fitted
```

`Fitted` is a dataclass with:
- `name`
- `params`: the chosen hyperparameters
- `val_auc`: validation ROC AUC of the chosen configuration
- `trials`: configurations tried
- `predict(df) -> np.ndarray`: conversion probabilities, one per row

Registry names, which are also the `--model` values: `logreg`, `xgboost`, `mlp`, `ft_transformer`,
`tabpfn`, `transductive`.

**Tuning rule, the same for every model:**
- Tune on the validation split, choose by validation ROC AUC, and touch the test split only once, at the
  end.
- Each model's trial budget lives in `experiments/config.yaml`, and the number of trials actually run is
  recorded in every result.
- TabPFN is not tuned. That's the point of the model, and section B says so.

### Runner: `python -m leadrank.run` (Nikunj)

```bash
python -m leadrank.run --model xgboost --n-train 2000 --seed 1 --out experiments/results/xgboost/n2000_s1.json
python -m leadrank.run --model xgboost --n-train full --seed 0 --out experiments/results/xgboost/full_s0.json
```

1. Load the cached data.
2. Draw the subset.
3. Call the registered `fit`.
4. Score the test split with `leadrank.metrics.evaluate`.
5. Write one JSON file:

```json
{
  "model": "xgboost", "n_train": 2000, "seed": 1,
  "test": {"capture": 0.0, "capture_of_ceiling": 0.0, "roc_auc": 0.0, "log_loss": 0.0},
  "val_auc": 0.0, "trials": 0, "params": {},
  "runtime_s": 0.0, "slurm_job_id": "", "host": "", "git_commit": ""
}
```

The sweep results go to `experiments/results/<model>/n<size>_s<seed>.json`, and the replication results
to `experiments/results/<model>/full_s<seed>.json`.

### Collection: `python -m leadrank.collect` (Nikunj)

Reads every result JSON and writes `experiments/results/summary.csv` (one row per run). Plots go to
`report/figures/`.

### Report files

- Sections: `report/sections/A.md` through `E.md`.
- Figures: `report/figures/`.
- Irteza compiles the PDF on December 12. Before then, check Milestone 3 on Canvas for any required
  format, page limit or video length.

---

## 3. Schedule

| Date | Irteza | Nikunj |
|---|---|---|
| **Fri 4 – Sat 5** | Wulver setup. Data module, model interface, config: pull request open by **Sat 18:00**, merged by **Sat night**. TabPFN memory test job | Wulver data upload and push access. Runner, CPU sweep job, replication job, collection. Logistic regression |
| **Sun 6** | XGBoost. Submit XGBoost replication (CPU, 3 seeds, full data) | MLP. Submit MLP replication (GPU) |
| **Mon 7** | TabPFN at 500 and 2,000 as single jobs | FT-Transformer. Submit FT-Transformer replication **Monday night** |
| **Tue 8** | Transductive transformer. Smoke task per model. **Code freeze 23:59** | Smoke task per model. **Code freeze 23:59** |
| **Wed 9** | **Launch 3 sweep arrays.** Draft sections A and B | **Launch 3 sweep arrays.** Draft section C |
| **Thu 10** | Rerun failures, commit results and logs. Demo notebook | Rerun failures, commit results. Collect both accounts' results, plots, draft section D |
| **Fri 11** | **Call:** write section E together. Record your video sections | Same |
| **Sat 12** | README "How to run". Compile the report PDF | Assemble the video |
| **Sun 13** | **Final check and submit** (buffer day) | Same |

"Code freeze" means no new features after Tuesday, only bug fixes. Anything not working by then goes to
the cut list (section 7).

---

## 4. Irteza: step by step

**Fri 4 – Sat 5**
1. **Get the latest code:** `git pull`.
2. **Wulver setup:** follow `experiments/wulver/README.md` on `ia393`.
   - Clone into `/course/2026/fall/ds/677/ikoutis/ia393/`.
   - Build the environment with `uv sync` on a CPU node.
   - Upload `train.csv` to `data/raw/`.
   - Add an SSH key on Wulver to GitHub and check that `git push` works from the login node.
   - Run `experiments/wulver/submit.sh experiments/wulver/env_check.sbatch` and confirm it passes.
3. **Write `src/leadrank/data.py`** exactly as in section 2.
   - Add a test that checks the split counts. It skips when the data is absent, so it passes on GitHub.
   - Write the parquet cache.
4. **Set up the model interface:**
   - Write `src/leadrank/models/__init__.py` with the `Fitted` dataclass and the registry. Put an empty
     slot in the registry for each of the six names.
   - Write `experiments/config.yaml`: sizes `[500, 2000, 10000, 50000]`, seeds `[0, 1, 2]`, and one
     trial-budget entry per model.
5. **Open the pull request by Sat 18:00** and message Nikunj when it's merged.
6. **TabPFN access:**
   - Confirm which TabPFN weights the installed `tabpfn` package loads.
   - Find out whether they need a Hugging Face login or licence acceptance.
   - Pin the version in `pyproject.toml`.
   - **On the login node,** download the weights into the course folder. Don't assume compute nodes have
     internet access.
7. **TabPFN memory test:** submit one GPU job that fits TabPFN on 2,000, 10,000 and 50,000 training rows
   and prints peak GPU memory.
   - If 50,000 doesn't fit in the 10 GB slice, record that as a limit. The claim only needs 2,000 or
     fewer.

**Sun 6**
1. **XGBoost** (`xgboost`):
   - Categoricals go in as integer codes.
   - Early stopping on validation.
   - Random or Optuna search within the budget in `experiments/config.yaml`.
2. **Replication:** submit 3 seeds on full data to the CPU partition, using Nikunj's `replicate_cpu.sbatch`.
   The target is 0.9601 ROC AUC.

**Mon 7**
1. **TabPFN** (`tabpfn`): the training subset is the context, with default settings and no tuning.
2. Run 500 and 2,000 as single GPU jobs to check runtime and results before the sweep.

**Tue 8**
1. **Transductive transformer** (`transductive`), adapted from Assignment 3:
   - Sets of labelled and unlabelled rows attend to each other, with no pretraining.
   - Scores are averaged over several random training contexts.
   - Tuning budget comes from the config.
2. **Smoke tasks:** submit one sweep task per model (500 rows, seed 0) to catch failures before Wednesday.
3. **Code freeze at 23:59.**

**Wed 9**
1. **Launch the sweeps:**
   ```bash
   experiments/wulver/submit.sh --job-name=sweep_xgboost experiments/wulver/sweep_cpu.sbatch xgboost
   experiments/wulver/submit.sh --job-name=sweep_tabpfn experiments/wulver/sweep.sbatch tabpfn
   experiments/wulver/submit.sh --job-name=sweep_transductive experiments/wulver/sweep.sbatch transductive
   ```
2. **Draft section A:** the model, the prior work (TabPFN, TabReD), and the claim.
3. **Draft section B:** the baselines, how each was tuned, and why the budget was fair.

**Thu 10**
1. **Check the jobs and rerun failures:** `sacct -X --starttime today`.
2. **Commit and push** results and logs from the Wulver login node.
3. **Build `demo/`:** a self-contained notebook.
   - It loads `summary.csv` and shows the main comparison.
   - If the data is present, it also runs a live 500-row TabPFN vs. XGBoost example.

**Fri 11:** the section E call, then record your video sections (A, B and your half of E).

**Sat 12**
1. **README:** finish "How to run", covering setup, data, and submitting jobs on Wulver.
2. **Report:** compile the PDF from `report/sections/`.

---

## 5. Nikunj: step by step

**Fri 4 – Sat 5**
1. **Get the latest code:** `git pull`.
2. **Wulver setup on `nk784`:**
   - Upload `train.csv` to `data/raw/` in your Wulver clone.
   - Add an SSH key on Wulver to GitHub and check that `git push` works from the login node.
3. **Write `src/leadrank/run.py`** to the section 2 contract.
   - Accept `--n-train full`.
   - Record `SLURM_JOB_ID`, the host, the git commit and the runtime.
   - Create the output folder if it doesn't exist.
   - Until Irteza's data pull request merges, code against the contract with a stub.
4. **Write `experiments/wulver/sweep_cpu.sbatch`:** a copy of `sweep.sbatch` with:
   - `--partition=course`
   - no `--gres` line
   - `--cpus-per-task=8`
5. **Write `experiments/wulver/replicate.sbatch <model>` (GPU) and `replicate_cpu.sbatch <model>` (CPU).**
   Slurm reads the partition from the `#SBATCH` lines before the script runs, so a script argument can't
   choose it; hence one script per partition, as with the sweep.
   - A 3-task array with seeds 0–2 on full data.
   - A longer time limit (12 hours) for the GPU models.
6. **Write `src/leadrank/collect.py`:** every result JSON → `experiments/results/summary.csv`.
7. **Logistic regression** (`logreg`):
   - Impute and standardize the numeric columns; one-hot the categorical columns.
   - Tune `C` on validation within the config budget.

**Sun 6**
1. **MLP** (`mlp`):
   - Early stopping on validation ROC AUC, then random or Optuna search within the budget.
   - Train in PyTorch on the GPU.
2. **Replication:** submit 3 seeds on full data. The target is 0.9500 ROC AUC.

**Mon 7**
1. **FT-Transformer** (`ft_transformer`), using `rtdl-revisiting-models` (already a project dependency).
   - It makes one token per feature, so attention memory is the limit on the 10 GB slice.
   - Use a smaller batch (about 256) and bf16 mixed precision for training.
   - Score in full precision.
2. **Replication:** submit it **Monday night**, since full data may take hours. The target is 0.9622 ROC
   AUC.

**Tue 8**
1. **Smoke tasks:** submit one sweep task per model (500 rows, seed 0).
2. **Code freeze at 23:59.**

**Wed 9**
1. **Launch the sweeps:**
   ```bash
   experiments/wulver/submit.sh --job-name=sweep_logreg experiments/wulver/sweep_cpu.sbatch logreg
   experiments/wulver/submit.sh --job-name=sweep_mlp experiments/wulver/sweep.sbatch mlp
   experiments/wulver/submit.sh --job-name=sweep_ft experiments/wulver/sweep.sbatch ft_transformer
   ```
2. **Draft section C:** the replication results vs. TabReD's Table 3.
   - Explain any gap. For example: we run 3 seeds where TabReD runs 15, our category encoding uses the
     training window only, and our tuning budgets differ from theirs.

**Thu 10**
1. **Check the jobs and rerun failures.** Commit and push results and logs from the Wulver login node.
2. **Collect:** once both of us have pushed, run `leadrank.collect` and commit `summary.csv`.
3. **Plots:**
   - Top-10% capture vs. training size, log x-axis, with mean ± sd across seeds per model, and the
     capture ceiling as a dashed line.
   - The same plot for ROC AUC.
   - A results table.
4. **Draft section D.**

**Fri 11:** the section E call, then record your video sections (C, D and your half of E).

**Sat 12:** assemble the video from both recordings.

---

## 6. Section E (together, Friday call)

Answer these four questions:
1. **Did the claim hold** at 500 and at 2,000, given the seed spread?
2. **At what training size does XGBoost catch up** with TabPFN, if it does?
3. **Does row attention alone** (the transductive transformer) **explain TabPFN's gain,** or is it the
   pretraining?
4. **Where does each model break,** what are the limits (10 GB GPU, 3 seeds, one dataset), and what would
   we test next?

A claim that turns out false is a valid result. We report what happened.

---

## 7. If we fall behind: cut in this order

1. The transductive transformer runs at 500 and 2,000 only. If that still doesn't fit, drop it and say
   so in section E.
2. The 50,000 runs use 2 seeds instead of 3.
3. Smaller tuning budgets, cut by the same factor for every tuned model.

**Never cut:** TabPFN and tuned XGBoost at 500 and 2,000. The claim stands on them.

---

## 8. Wulver rules (both)

- **Never train on the login node.** Submit every job through `experiments/wulver/submit.sh`, so it
  bills your own course account.
- **GPU jobs** use one `a100_10g` slice. **CPU jobs** (logistic regression, XGBoost) use the `course`
  partition.
- **Scripts need Linux line endings.** If `sbatch` fails with `$'\r'`, run `dos2unix` on the script.
- **Model weights and packages** are downloaded on the login node, not inside jobs.
- **Commit results from the login node** after the jobs finish. If pushing from Wulver doesn't work,
  download the results through MobaXterm and commit from your laptop.
- **The queue is unpredictable.** Launching the sweeps on Wednesday leaves Thursday and Sunday for
  reruns, so don't let the launch slip.
