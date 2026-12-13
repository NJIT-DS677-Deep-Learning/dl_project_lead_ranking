## A. Model and claim

### The problem

Businesses that sell through quotes, such as insurers, roofers and mortgage brokers, collect many
people who ask for a price and never buy. A sales team that calls the most likely buyers first wins
more of them for the same effort, so the task is to **rank open quotes by their chance of
converting**. The difficulty for a small business is data. It has a few hundred to a few thousand past
quotes with a known outcome, not the hundreds of thousands that large tabular benchmarks assume. We ask
which model ranks best when labelled data is that scarce.

### Dataset and split

We use **Homesite Quote Conversion** (Kaggle): 260,753 home-insurance quotes from one insurer, each
labelled by whether the customer bought (`QuoteConversion_Flag`). We follow the **time-based split of
the TabReD benchmark** (Rubachev et al., ICLR 2025):

| Split | Period | Quotes | Converted |
|---|---|---:|---:|
| Train | before Feb 2015 | 224,320 | 42,349 (18.9%) |
| Validation | Feb–Mar 2015 | 20,138 | 3,397 (16.9%) |
| Test | Apr–May 2015 | 16,295 | 3,148 (19.3%) |

TabReD argues that random splits overstate tabular models. In practice a model is trained on past
quotes and used on future ones, and the data changes in between. We train only on the earlier window,
choose settings on the validation months and report on the test months, which no model sees before
scoring. Our loader reproduces TabReD's split counts exactly and fails if they differ.

After preprocessing there are 299 features: 253 numeric, 23 binary and 23 categorical. The quote date
becomes day of week, day of month, day of year and month. Categories are encoded from the training
window only. Categories under 1% of training quotes, and categories first seen later, share one
"other" code.

### The model: TabPFN

TabPFN (Hollmann et al., *Nature* 2025) is a transformer **pretrained on a very large number of synthetic
tabular datasets** drawn from a prior over data-generating processes. It is never trained on the target data.
At prediction time it reads the labelled training rows as **context**, together with the rows to
score, and outputs class probabilities in a single forward pass. Attention runs both across features
and across rows, so each row to score can look at similar labelled rows. In effect, the model has
learned how to learn from a small table.

This is why we expect it to do well with little data. A gradient-boosted tree with 500 rows has to
estimate everything from those 500 rows, and its hyperparameters must be tuned on a validation set.
TabPFN brings a prior learned from synthetic data, and it has nothing to tune.

We use the default checkpoint of the `tabpfn` package (version 9.2.0, TabPFN-3.5 weights,
non-commercial licence) with default settings. The training subset is the context, and no
hyperparameters are searched. Each run uses at most 50,000 context rows, which fits in a 10 GB A100
slice (7.3 GiB peak at 50,000 rows).

**What pretraining adds.** To separate the effect of pretraining from the effect of attention across
rows, we also train a **transductive row-attention transformer** from scratch, adapted from DS 677
Assignment 3. It attends across rows like TabPFN but learns only from the Homesite training subset.
Section B describes it, and section E compares the two.

### The claim

> **With 2,000 or fewer labelled quotes, TabPFN captures more converting customers in the top 10% of
> the ranked list than a tuned XGBoost on TabReD's Homesite time-based split.**

**Metric.** The metric is **top-10% capture**: the share of all converting customers in the test months
whose quotes rank in the top 10% of the model's list. This is the number a sales team works with: call
the top tenth of the list and count how many of the eventual buyers you reached. Ties at the cutoff are
split in proportion, so a model with coarse scores gains nothing from row order.

**Ceiling.** 1,630 quotes fit in the top 10% of the 16,295 test quotes, and 3,148 of the test quotes
converted. So even a perfect ranking captures at most 1,630 / 3,148 = **0.518** of buyers. We report
capture both raw and as a fraction of this ceiling.

**Secondary metrics.** ROC AUC (the ranking quality over the whole list, and TabReD's metric) and
log-loss.

**How the claim is tested.** The test was fixed before any results came in:

- **Training sizes:** 500 and 2,000 quotes, drawn at random from the training window. These are the
  sizes the claim covers. Sizes 10,000 and 50,000, and the full window, show where the picture changes
  (section D).
- **Seeds:** 3 seeds (0, 1, 2) per size. For a given seed, every model trains on the **same rows**, so
  models can be compared seed by seed.
- **Verdict:** the claim holds at a size if TabPFN's top-10% capture is higher than tuned XGBoost's,
  judged against the spread across seeds. Section E reports the verdict, including where the claim
  fails.

### References

- Rubachev et al. *TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning
  Benchmarks.* ICLR 2025.
- Hollmann et al. *Accurate predictions on small data with a tabular foundation model.* Nature, 2025.
- Chen and Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
- Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data.* NeurIPS 2021.
