# B. Baselines and tuning

## The baseline the claim is measured against: tuned XGBoost

Gradient-boosted trees are the standard to beat on tabular data. On TabReD's Homesite split, XGBoost
is among the strongest models (0.9601 test ROC AUC in TabReD's Table 3). The claim needs a strong
opponent, so XGBoost is tuned at every training size.

- **Search:** random search over **30 configurations** per run. The ranges are:

  | Parameter | Range |
  |---|---|
  | `max_depth` | 3–10 |
  | `learning_rate` | 0.01–0.2, log scale |
  | `subsample` | 0.5–1.0 |
  | `colsample_bytree` | 0.3–1.0 |
  | `reg_lambda` | 0.1–10, log scale |
  | `min_child_weight` | 0.5 up to a cap set by training size |

- **The `min_child_weight` cap.** Without it, a 500-row search can pick a weight no leaf can reach,
  so the trees never split and ROC AUC is 0.5. The cap is the largest weight a set that size can
  satisfy.
- **Training:** up to 5,000 trees, with early stopping after 200 rounds without improvement in
  validation log-loss. Splits on categorical codes are XGBoost's native categorical splits.
- **Selection:** the configuration with the best **validation ROC AUC** is kept, then scored once on
  the test months.
- **Full data:** the same search on all 224,320 training quotes reaches **0.960** test ROC AUC
  against TabReD's 0.9601 (section C). The baseline is therefore at published strength, not a weak
  stand-in.

## Other baselines and comparison models

All six models share one interface: each gets the same training subset and the same validation
months, chooses its settings by validation ROC AUC, and never sees the test months before scoring.

| Model | Role | Setup | Tuning budget per run |
|---|---|---|---|
| **TabPFN** | the claim's model | Pretrained; the training subset is its context (section A) | **None**, by design |
| **XGBoost** | the claim's baseline | As above | 30 configurations |
| **Logistic regression** | simple baseline | Numeric columns median-filled and standardized, binary columns as 0/1, categories one-hot | 10 values of C, log grid from 1e-4 to 100 |
| **MLP** | deep baseline | TabReD's MLP and Homesite search space: 1–4 blocks of width 128–2048, dropout, AdamW | 20 Optuna (TPE) trials |
| **FT-Transformer** | deep baseline (attention over columns) | TabReD's search space: 1–4 blocks of width 32–256, 8 heads | 10 Optuna (TPE) trials |
| **Transductive transformer** | ablation: attention over rows, no pretraining | Adapted from Assignment 3 (below) | 8 random configurations |

**Training details for the neural models (MLP, FT-Transformer, transductive):**
- They train with early stopping on validation ROC AUC and keep their best epoch.
- The MLP and FT-Transformer use TabReD's preprocessing: numeric columns quantile-transformed to a
  normal shape, and categories learned on the training subset.
- With 500 rows, TabReD's fixed batch of 1,024 would give one optimizer step per epoch. So the
  batch size shrinks with the training set, keeping about 16 steps per epoch.
- The FT-Transformer trains in bf16 on a 10 GB GPU slice and is scored in full precision.

**The transductive transformer.** It is adapted from DS 677 Assignment 3:
- **Sets of rows.** Rows are processed in sets of 128 labelled training rows and 128 unlabelled rows,
  through a fixed layer norm, one-head self-attention across the rows (no positional encoding, since
  row order means nothing) and a linear head. Labels are never an input: unlabelled rows shape each
  other only through attention.
- **Unlabelled rows.** In training they are drawn from the validation months' features, never their
  labels. At scoring time each test row sits in the unlabelled half of a set, and its score is
  averaged over 8 random draws of labelled context.
- **Two changes from the assignment:**
  - a linear embedding from Homesite's several hundred encoded inputs to the model width;
  - a residual connection around attention, so each row's own features reach the head directly.
- **Search space:** width 64–256, dropout 0–0.3, learning rate 1e-4 to 3e-3, and weight decay.

## Is the comparison fair?

1. **The tuning budget favours the baseline.** XGBoost gets 30 configurations at every size, and TabPFN
   gets none. If TabPFN still wins, tuning didn't decide it. If XGBoost wins, the extra search may be
   part of the reason. Either way the bias runs against the claim, which makes it a harder test.
2. **The validation set favours the tuned models.** Every model may use the 20,138 validation quotes:
   - XGBoost and the neural models use them for **early stopping and model selection**;
   - TabPFN only scores them, to report validation AUC;
   - the transductive transformer also uses their features (not labels) as unlabelled rows.

   A real business with 500 labelled quotes would not also have 20,000 labelled validation quotes. In
   that sense the tuned models get more labelled data than the training size suggests. We kept the
   validation set fixed because it is TabReD's protocol and it keeps every run comparable. Section E
   discusses what this means for the claim.
3. **Same data per seed.** For each seed, every model trains on the same randomly drawn rows. Seeds
   0–2 pair across models, so differences between models aren't caused by different samples.
4. **Every run finished its budget.** All 72 sweep runs and 9 replication runs completed with exit code
   0, and no neural-model run was cut short by its time limit.
5. **Compute differs, and we report it.** TabPFN and the neural models run on a 10 GB A100 slice.
   XGBoost and logistic regression run on 8 CPU cores. Average time per run at 500 rows:

   | Model | Time per run, 500 rows |
   |---|---|
   | TabPFN | 93 s (no search) |
   | XGBoost | 489 s (30 configurations) |
   | MLP | 94 s |
   | FT-Transformer | 1,593 s |

   Because the hardware differs, we don't compare speed in the conclusions.

## Reproducibility

Every result file records the model, size, seed, chosen hyperparameters, validation ROC AUC, all trials,
runtime, Slurm job ID, host and git commit. Each run also saves per-quote test scores (except the
TabPFN, XGBoost and transductive sweeps, which ran before score saving was added). All jobs ran on
NJIT's Wulver cluster through the scripts in `experiments/wulver/`. Package versions are pinned in
`uv.lock`.
