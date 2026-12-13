## D. Training-size sweep

### Design

- **Training sizes.** We drew training sets of 500, 2,000, 10,000 and 50,000 quotes at random from the
  training window (quotes before February 2015).
- **Seeds.** Each seed draws a fresh subset, and every model trains on the same subset for a given seed,
  so results pair up across models seed by seed. We ran seeds 0–2.
- **Validation and test stay fixed.** The validation months (February–March 2015) are used for early
  stopping and for choosing settings. The test months (April–May 2015) are scored once per run.

Six models, each with the tuning budget we fixed before the runs:

| Model | Tuning on the validation months |
|---|---|
| TabPFN | None: default settings, with the training subset as its context |
| XGBoost | Random search over 30 configurations |
| Transductive transformer | Random search over 8 configurations |
| Logistic regression | 10 values of the regularization strength C |
| MLP | 20 configurations, Optuna's TPE sampler, TabReD's search space |
| FT-Transformer | 10 configurations, Optuna's TPE sampler, TabReD's search space |

**Metrics.**
- **Top-10% capture**, fixed in advance as the claim's metric: the share of all converting test quotes
  that land in the 10% of quotes the model ranks highest.
- **Its ceiling is 0.518.** 19.3% of test quotes convert (3,148 of 16,295), and the top 10% holds only
  1,630 quotes, so at most 1,630 / 3,148 = 0.518 of converters can be captured.
- **ROC AUC**, which measures the whole ranking. We report it as exploratory.

All 72 sweep runs completed on Wulver with exit code 0.

### Results

![Top-10% capture vs. training size](../figures/capture_vs_size.png)

![ROC AUC vs. training size](../figures/auc_vs_size.png)

Mean ± sample sd over 3 seeds, test months. The best mean in each column is in bold. Full-data runs are
the replications from section C.

**Top-10% capture**

| Model | 500 | 2,000 | 10,000 | 50,000 | Full (224,320) |
|---|---:|---:|---:|---:|---:|
| TabPFN | **0.481 ± 0.028** | 0.504 ± 0.001 | 0.510 ± 0.001 | 0.513 ± 0.001 | — |
| XGBoost (tuned) | 0.472 ± 0.021 | **0.508 ± 0.002** | **0.514 ± 0.001** | 0.515 ± 0.000 | **0.516 ± 0.000** |
| Transductive transformer | 0.272 ± 0.009 | 0.389 ± 0.002 | 0.496 ± 0.010 | 0.510 ± 0.004 | — |
| Logistic regression | 0.339 ± 0.019 | 0.453 ± 0.009 | 0.489 ± 0.009 | 0.493 ± 0.002 | — |
| MLP | 0.285 ± 0.004 | 0.435 ± 0.001 | 0.490 ± 0.007 | 0.511 ± 0.001 | 0.513 ± 0.000 |
| FT-Transformer | 0.435 ± 0.074 | 0.499 ± 0.003 | 0.508 ± 0.006 | **0.516 ± 0.000** | 0.513 ± 0.006 |

**ROC AUC**

| Model | 500 | 2,000 | 10,000 | 50,000 | Full (224,320) |
|---|---:|---:|---:|---:|---:|
| TabPFN | **0.937 ± 0.004** | **0.951 ± 0.001** | **0.956 ± 0.001** | **0.959 ± 0.000** | — |
| XGBoost (tuned) | 0.920 ± 0.003 | 0.943 ± 0.000 | 0.951 ± 0.000 | 0.955 ± 0.001 | **0.960 ± 0.001** |
| Transductive transformer | 0.762 ± 0.013 | 0.855 ± 0.004 | 0.920 ± 0.011 | 0.937 ± 0.008 | — |
| Logistic regression | 0.843 ± 0.012 | 0.912 ± 0.001 | 0.929 ± 0.005 | 0.930 ± 0.002 | — |
| MLP | 0.777 ± 0.007 | 0.900 ± 0.003 | 0.927 ± 0.003 | 0.945 ± 0.001 | 0.950 ± 0.000 |
| FT-Transformer | 0.882 ± 0.035 | 0.940 ± 0.008 | 0.947 ± 0.002 | 0.958 ± 0.001 | 0.959 ± 0.007 |

### The claim's comparison, seed by seed

![TabPFN minus XGBoost per seed](../figures/claim_paired_diff.png)

TabPFN minus XGBoost on the same training rows:

| Training quotes | Capture, seeds 0 / 1 / 2 | ROC AUC, seeds 0 / 1 / 2 |
|---|---|---|
| 500 | +0.001 / +0.013 / +0.011 | +0.017 / +0.016 / +0.018 |
| 2,000 | −0.001 / −0.002 / −0.007 | +0.010 / +0.007 / +0.009 |

- **At 500 quotes,** TabPFN captures more converters than XGBoost on all three seeds.
- **At 2,000 quotes,** XGBoost captures more on all three seeds, by 0.001 to 0.007.
- **At 10,000 and 50,000,** XGBoost stays ahead on capture.
- **On ROC AUC,** TabPFN is ahead on all 12 seed pairs, by about 0.017 at 500 quotes and about 0.004 at
  50,000.

### What else the sweep shows

- **Capture saturates early.** By 2,000 quotes TabPFN and XGBoost reach 97–98% of the 0.518 ceiling.
  From there the gaps between the strongest models are at most 0.01, smaller than the spread between
  seeds at 500 quotes.
- **Networks trained from scratch need far more data.**
  - At 500 quotes, the MLP (0.285) and the transductive transformer (0.272) capture about 60% as many
    converters as TabPFN (0.481).
  - Logistic regression levels off near 0.49 capture and 0.93 ROC AUC.
  - The MLP and the transductive transformer come within 0.005 of XGBoost's capture only at 50,000
    quotes.
- **The FT-Transformer is the strongest network trained from scratch, but it is unstable when data is
  scarce.**
  - At 500 quotes its capture swings across seeds from 0.350 to 0.486 (0.435 ± 0.074).
  - At 50,000 quotes it ties XGBoost on capture (0.516 against 0.515) and comes close to TabPFN on ROC AUC
    (0.958 against 0.959).
- **Seed variance shrinks with data.** Every model's spread is largest at 500 quotes.

### Cost

Median wall time per run, including tuning:

| Model | Hardware | 500 | 2,000 | 10,000 | 50,000 |
|---|---|---:|---:|---:|---:|
| TabPFN | 10 GB GPU slice | 1.6 min | 2.2 min | 3.2 min | 9.4 min |
| XGBoost | 8 CPU cores | 7.9 min | 8.9 min | 12.7 min | 18.4 min |
| Transductive transformer | 10 GB GPU slice | 0.8 min | 0.9 min | 1.6 min | 2.4 min |
| Logistic regression | 8 CPU cores | < 0.1 min | 1.4 min | 1.5 min | 1.7 min |
| MLP | 10 GB GPU slice | 1.5 min | 3.1 min | 3.0 min | 5.6 min |
| FT-Transformer | 10 GB GPU slice | 23 min | 39 min | 86 min | 209 min |

GPU memory never exceeded the slice. The peaks were:
- FT-Transformer: 9.5 GiB, splitting batches into chunks when needed
- TabPFN: 7.3 GiB
- MLP: 0.8 GiB
- transductive transformer: 0.2 GiB
