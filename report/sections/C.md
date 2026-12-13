## C. Replication: does our pipeline reproduce TabReD on full data?

Before testing the claim on small training sets, we checked that our pipeline reproduces TabReD's
published Homesite results when it trains on the whole training window. If our data preparation, split
or models were off, the small-data comparison in section D would mean little.

### Setup

- **Data and split.** TabReD's Homesite preparation and time-based split. The training window is quotes
  before February 2015 (224,320 quotes, 42,349 converted). Validation is February–March 2015 (20,138).
  Test is April–May 2015 (16,295, of which 3,148 converted). Our data module refuses to run unless these
  counts match TabReD's exactly.
- **Metric.** ROC AUC on the test months, as in TabReD's Table 3.
- **Hardware.** One 10 GB slice of an A100 (MIG 2g.10gb) on NJIT's Wulver cluster for the neural
  models. XGBoost ran on 16 CPU cores.
- **Seeds.** 3 seeds (0–2) per model. TabReD averages 15.

The two kinds of model were replicated in different ways:

- **XGBoost** ran its own random search over 30 configurations on the full training window, with early
  stopping on the validation months.
- **MLP and FT-Transformer** trained TabReD's published tuned Homesite configurations as they are
  (`paper/exp/<model>/homesite-insurance/evaluation/0.toml` in the TabReD repository), with no search. A
  search on full data didn't fit our hardware: TabReD's own run of its tuned FT-Transformer took 2.5 hours
  on a full 80 GB A100.

### Results

| Model | TabReD (test ROC AUC) | Ours, seeds 0 / 1 / 2 | Ours, mean ± sd |
|---|---:|---:|---:|
| XGBoost | 0.9601 | 0.9604 / 0.9599 / 0.9609 | 0.9604 ± 0.0005 |
| MLP | 0.9500 | 0.9500 / 0.9499 / 0.9497 | 0.9498 ± 0.0002 |
| FT-Transformer | 0.9622 | 0.9508 / 0.9636 / 0.9625 | 0.9590 ± 0.0071 |

- **XGBoost and the MLP reproduce TabReD to within 0.0003.**
- **Two of the three FT-Transformer seeds match or exceed TabReD's 0.9622.**
- **Validation agrees too.** Our FT-Transformer reaches 0.9589, 0.9587 and 0.9585 on the validation
  months against TabReD's 0.9585. Our MLP reaches 0.9491–0.9495 against 0.9498.
- **Training lengths match.** Our FT-Transformer runs peaked at epochs 105, 124 and 105; TabReD's peaked
  at 122. Each seed took 1.6–1.8 hours on our 10 GB slice.

### Why FT-Transformer seed 0 falls short

Seed 0 matches the other seeds on validation but loses about 0.012 ROC AUC on the test months. Comparing
its test scores quote by quote with seeds 1 and 2 locates the problem.

- **The disagreement is concentrated.** 1,074 test quotes get very different scores from seed 0 (a
  logit difference above 2), and 914 of them have `Field7 = 2`.
- **That value is new in the test months.**

  | Window | Quotes with `Field7 = 2` |
  |---|---|
  | Training | 114 of 224,320 (0.05%) |
  | Validation | 29 of 20,138 (0.14%) |
  | Test | 3,415 of 16,295 (21%) |

- **Seed 0 is fine on the rest.** On the other test quotes it reaches 0.966 ROC AUC, against 0.968 and
  0.967 for seeds 1 and 2.

So this is not a bug. It's a shift in the data between the training and test months: a value that is
almost absent in training becomes common after March 2015. One training run handles it badly and two
don't. Because the shift is barely visible in the validation months, early stopping can't catch it. This
is the kind of temporal drift TabReD's time-based split was designed to expose, and we return to it in
section E.

### Differences from TabReD

- **Seeds.** 3 seeds instead of 15, so our means are less precise. The FT-Transformer's spread is driven
  by seed 0 above.
- **Tuning.** We did no search for the MLP and FT-Transformer on full data; we trained TabReD's tuned
  configurations. XGBoost was tuned by our own 30-configuration search.
- **Category codes.** We count category frequencies on the training window only, where TabReD counts them
  over all rows, test months included. A category that is rare or unseen before February 2015 gets a
  shared "other" code. We decided this before any run, so that test-month frequencies don't leak into
  the encoding.
- **Memory.** Homesite gives the FT-Transformer about 300 tokens per quote. To fit a 10 GB slice, we
  computed attention with PyTorch's `scaled_dot_product_attention` and trained in bfloat16. A test checks
  that the attention gives the same outputs as the original implementation. Validation and test scoring
  run in full precision.
