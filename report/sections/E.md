## E. Analysis and outlook

### Did the claim hold?

The claim: with 2,000 or fewer labelled quotes, TabPFN captures more converting customers in the top
10% than a tuned XGBoost. The metric and the test were fixed in advance (section A).

| Training quotes | Top-10% capture, mean ± sd | Seeds where TabPFN is ahead | Verdict |
|---|---|---|---|
| 500 | TabPFN 0.481 ± 0.028, XGBoost 0.472 ± 0.021 | 3 of 3 (+0.001, +0.013, +0.011) | **Not shown** |
| 2,000 | TabPFN 0.504 ± 0.001, XGBoost 0.508 ± 0.002 | 0 of 3 | **Does not hold** |

- **At 2,000 quotes the claim does not hold.** XGBoost captures more converters on every seed, by
  0.001 to 0.007. The mean gap is small, 0.003 or about 11 of the 3,148 test-month buyers, but it runs
  against the claim every time.
- **At 500 quotes TabPFN is ahead on every seed, but that is not enough to call the claim shown.**
  - Three wins out of three has a one-sided sign-test p-value of 0.125.
  - The mean seed-by-seed gap, 0.008 (about 27 buyers), is smaller than the spread across seeds (sd
    0.021 to 0.028).
- **So the claim as stated is not supported.** The direction favours TabPFN at 500 quotes only, and
  three seeds cannot separate that from noise. The 10-seed follow-up below fails its pre-registered
  pass rule at both sizes too.

### Follow-up: XGBoost without the validation months

In the sweep, XGBoost chose its settings and stopped early on 20,138 labelled validation quotes that
TabPFN never used (section B). A business with 500 labelled quotes would not have them. To measure how
much that helped, we added `xgboost_cv`:

- the same 30 configurations as `xgboost`, drawn from the same seed stream;
- each one scored by stratified 5-fold cross-validation inside the training quotes, with early stopping
  on each fold's held-out part;
- the best configuration refit on all training quotes. The validation labels are never used.

TabPFN and both versions of XGBoost ran on 10 seeds at 500 and 2,000 quotes, each run saving its
per-quote test scores. This test was designed after we saw the sweep, so it is a **follow-up
experiment**. It does not replace the verdict above. Its design and pass rule were committed to
`PROGRESS_LOG.md` before any job ran: the claim holds at a size if the mean TabPFN − `xgboost_cv`
capture difference is above 0 and its 95% bootstrap interval, over seeds and test quotes, excludes 0.
The original `xgboost` reruns reproduce the sweep's seeds 0–2 exactly. The TabPFN reruns match them
on capture to five decimals and on ROC AUC to within 0.0002.

| Training quotes | TabPFN | XGBoost, validation months | XGBoost, CV on training quotes only | TabPFN − `xgboost_cv`: mean [95% CI] | Seeds TabPFN ahead | Pass rule |
|---|---:|---:|---:|---|---|---|
| 500 | 0.475 ± 0.034 | 0.469 ± 0.013 | 0.463 ± 0.014 | +0.012 [−0.010, +0.027] | 9 of 10 (p = 0.011) | **Not met** |
| 2,000 | 0.505 ± 0.001 | 0.505 ± 0.004 | 0.503 ± 0.004 | +0.002 [−0.001, +0.005] | 7 of 10 (p = 0.17) | **Not met** |

Top-10% capture on the test months, mean ± sd over seeds 0–9. The interval is a 95% bootstrap over
seeds and, within each, test quotes (2,000 resamples); p is a one-sided sign test over seeds.

![TabPFN minus each XGBoost per seed, with 95% bootstrap intervals](../figures/claim_check.png)

- **The validation months helped XGBoost, but only a little.**
  - On capture, they are worth 0.006 at 500 quotes and 0.002 at 2,000. That is ahead on 8 of 10 seeds
    at each size (two-sided sign test p = 0.11).
  - On ROC AUC, they are worth 0.005 and 0.002, ahead on 9 of 10 seeds.
- **The pass rule is not met at either size.**
  - At 500 quotes TabPFN is ahead of `xgboost_cv` by 0.012 on average (about 38 buyers) and on 9 of 10
    seeds, but the 95% interval runs from −0.010 to +0.027 and includes 0.
  - One subset decides it. On seed 5, TabPFN's top-10% capture falls to 0.390 against 0.457 for
    `xgboost_cv`, while its ROC AUC is level with XGBoost's (difference −0.0002).
  - At 2,000 quotes the mean gap is 0.002, and its interval also includes 0.
- **Against the original XGBoost, more seeds turn 2,000 quotes into a tie.** TabPFN − `xgboost` is
  +0.000 [−0.003, +0.003], with TabPFN ahead on 4 of 10 seeds. The sweep's 3 seeds had XGBoost ahead on
  all three; over 10 the two are level. At 500 quotes it is +0.006 [−0.013, +0.019], ahead on 8 of 10.
  Neither changes the pre-registered verdict above.
- **On ROC AUC (exploratory), TabPFN's lead is clear.** Against `xgboost_cv` it is +0.018
  [+0.012, +0.023] at 500 quotes and +0.012 [+0.010, +0.014] at 2,000. Both intervals exclude 0.

### Where XGBoost catches up, and why the metric stops separating models

- **On capture, XGBoost catches up by 2,000 quotes and stays slightly ahead** at 10,000 and 50,000.
- **But the metric is close to its ceiling by then.** At 2,000 quotes TabPFN reaches 97.3% of the 0.518
  ceiling and XGBoost 98.1%. Both place nearly every buyer they could in the top 10%. From that point
  on, top-10% capture mostly measures the order of a few hundred quotes near the cutoff.
- **On ROC AUC (exploratory), XGBoost never catches up within 50,000 quotes.** TabPFN is ahead on all
  12 seed pairs:
  - at 500 quotes, 0.937 vs 0.920;
  - at 2,000 quotes, 0.951 vs 0.943;
  - at 50,000 quotes, 0.959 vs 0.955.

  TabPFN on 50,000 quotes almost matches XGBoost trained on all 224,320 (0.960). So TabPFN ranks the
  list as a whole better at every size we tested. The top-10% cut is where the two models are closest.
- **This was not the metric fixed in advance.** We report it as an exploratory finding, not as support
  for the claim.

### What pretraining adds

TabPFN and the transductive transformer both attend across rows, and only TabPFN is pretrained. Their
gap shows what pretraining contributes:

| Training quotes | TabPFN capture | Transductive capture | TabPFN AUC | Transductive AUC |
|---|---:|---:|---:|---:|
| 500 | 0.481 | 0.272 | 0.937 | 0.762 |
| 2,000 | 0.504 | 0.389 | 0.951 | 0.855 |
| 10,000 | 0.510 | 0.496 | 0.956 | 0.920 |
| 50,000 | 0.513 | 0.510 | 0.959 | 0.937 |

- **Attention across rows alone does not explain TabPFN's small-data performance.**
  - Without pretraining, the transductive model needs about 10,000 quotes to match TabPFN's capture at
    500 (0.496 vs 0.481).
  - On ROC AUC, it comes within 0.001 of TabPFN's 500-quote score only at 50,000 quotes (0.9366 vs
    0.9369).
- **The gap closes as data grows.** Pretraining matters most exactly where the claim is about.
- **This is not a clean ablation.** The transductive model is also much smaller: one attention layer,
  one head, trained in minutes. Part of the gap is capacity, not only pretraining. A fair statement is
  that **pretraining plus scale**, not attention across rows by itself, is what helps at 500 quotes.

### Where each model breaks

- **TabPFN.**
  - It is limited by context size: we ran it up to 50,000 quotes (7.3 GiB on the 10 GB slice), not on
    the full window.
  - It cannot be tuned to a metric such as top-10% capture.
  - The top of its list is unstable on small samples. On one 500-quote subset (follow-up seed 5) its
    top-10% capture is 0.390, against 0.457 for an XGBoost tuned the same way, while its ROC AUC is level.
  - The checkpoint we used has a **non-commercial licence**. That matters for the industry application:
    a business would need a commercial licence to deploy it.
- **XGBoost.**
  - It is weakest at 500 quotes, where its ranking quality (AUC 0.920) trails TabPFN's.
  - It depends on a tuning search. Choosing that search on the training quotes instead of the
    validation months costs it a little (follow-up above).
- **FT-Transformer.**
  - It is unstable when data is scarce: capture at 500 quotes ranges from 0.350 to 0.486 across seeds.
  - It is the most expensive model: 209 minutes per run at 50,000 quotes.
  - On full data, one seed out of three handles the `Field7` shift badly (section C).
- **MLP, logistic regression and the transductive transformer** trail far behind at 500 and 2,000
  quotes. They catch up only with tens of thousands of quotes, which is exactly what a small business
  doesn't have.
- **Every model faces drift.** `Field7 = 2` goes from 0.05% of training quotes to 21% of test quotes,
  and the validation months show almost none of it. A model chosen on validation can still fail on the
  next months. A business would need to monitor its inputs over time, not only test once.

### Limits of this study

1. **The validation set favours the tuned models.** In the sweep, XGBoost and the neural models used
   20,138 labelled validation quotes for early stopping and for choosing settings (section B). For
   XGBoost we measured this advantage in the follow-up: 0.006 of capture at 500 quotes and 0.002 at
   2,000. It biased the main comparison slightly against the claim. It does not change either verdict.
   We did not measure it for the neural models.
2. **Few seeds outside the follow-up.** The main sweep has 3 seeds per model, and TabReD uses 15. The
   follow-up has 10 seeds for TabPFN and both versions of XGBoost, at 500 and 2,000 quotes only.
3. **Bootstrap intervals only in the follow-up.** The sweep's TabPFN and XGBoost runs predate saved
   per-quote scores, so the main verdict compares seeds. The follow-up's intervals also resample test
   quotes.
4. **One dataset and one cutoff.** Homesite is one insurer, and the 10% cutoff sits close to the
   ceiling.
5. **Hardware.** A 10 GB GPU slice capped TabPFN's context at 50,000 quotes, and it ruled out a
   full-data search for the neural models.

### What we would test next

1. **More seeds at 500 quotes.** One unlucky subset decides the follow-up's interval. More seeds would
   show how often TabPFN's top-10% list fails at this size, and whether its lead holds otherwise.
2. **The same budget for the neural models.** Give the MLP and FT-Transformer only the labelled quotes,
   split into training and validation, as `xgboost_cv` does.
3. **Tighter cutoffs** (top 1–5%), where the ceiling is not binding. These would be chosen after seeing
   our results, so they would have to be reported as exploratory.
4. **More seeds and more datasets**, starting with TabReD's other time-split tasks.
5. **Drift handling**: retraining on recent months, or flagging inputs that shift between the training
   and scoring periods.

### What this means in practice

- **With a few hundred labelled quotes, TabPFN gives a better overall ranking with no tuning.** Over
  10 seeds it beats an XGBoost tuned on the same few quotes on ROC AUC, with an interval clear of 0.
  Its top-10% list is ahead on 9 of 10 seeds but can fail on an unlucky sample, so the call-list
  advantage is not established.
- **For the top-10% call list,** a tuned XGBoost is just as good from about 2,000 quotes, even without
  extra validation data, and it has no licence restriction.
- **Neither result replaces watching for drift.** The months a model is used on can differ from the
  months it learned from.
