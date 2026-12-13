## E. Analysis and outlook

> **Draft for the call.** Lines marked **[decide]** are framing choices we make together.

### Did the claim hold?

The claim: with 2,000 or fewer labelled quotes, TabPFN captures more converting customers in the top
10% than a tuned XGBoost. The metric and the test were fixed in advance (section A).

| Training quotes | Top-10% capture, mean ± sd | Seeds where TabPFN is ahead | Verdict |
|---|---|---|---|
| 500 | TabPFN 0.481 ± 0.028, XGBoost 0.472 ± 0.021 | 3 of 3 (+0.001, +0.013, +0.011) | **Not shown** |
| 2,000 | TabPFN 0.504 ± 0.001, XGBoost 0.508 ± 0.002 | 0 of 3 | **Does not hold** |

- **At 2,000 quotes the claim does not hold.** XGBoost captures more converters on every seed, by
  0.001 to 0.007. The mean gap is small, 0.003 or about 11 of the 3,148 test-month buyers, but it runs against the
  claim every time.
- **At 500 quotes TabPFN is ahead on every seed, but that is not enough to call the claim shown.**
  - Three wins out of three has a one-sided sign-test p-value of 0.125.
  - The mean seed-by-seed gap, 0.008 (about 27 buyers), is smaller than the spread across seeds (sd 0.021 to
    0.028).
- **So the claim as stated is not supported.** **[decide]** Whether to say "not supported" or
  "supported only directionally at 500".

### Where XGBoost catches up, and why the metric stops separating models

- **On capture, XGBoost catches up by 2,000 quotes and stays slightly ahead** at 10,000 and 50,000.
- **But the metric is close to its ceiling by then.** At 2,000 quotes TabPFN reaches 97.3% of the 0.518
  ceiling and XGBoost 98.1%. Both place nearly every buyer they could in the top 10%. From that point on,
  top-10% capture mostly measures the order of a few hundred quotes near the cutoff.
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

- **Attention across rows alone does not explain TabPFN's small-data performance.** Without
  pretraining, the transductive model needs about 10,000 quotes to match TabPFN's capture at 500
  (0.496 vs 0.481). On ROC AUC it comes within 0.001 of TabPFN's 500-quote score only at 50,000 quotes (0.9366 vs 0.9369).
- **The gap closes as data grows.** Pretraining matters most exactly where the claim is about.
- **This is not a clean ablation.** The transductive model is also much smaller: one attention layer,
  one head, trained in minutes. Part of the gap is capacity, not only pretraining. A fair statement is
  that **pretraining plus scale**, not attention across rows by itself, is what helps at 500 quotes.

### Where each model breaks

- **TabPFN.**
  - It is limited by context size: we ran it up to 50,000 quotes (7.3 GiB on the 10 GB slice), not on
    the full window.
  - It cannot be tuned to a metric such as top-10% capture.
  - The checkpoint we used has a **non-commercial licence**. That matters for the industry application:
    a business would need a commercial licence to deploy it.
- **XGBoost.**
  - It is weakest at 500 quotes, where its ranking quality (AUC 0.920) trails TabPFN's.
  - It depends on a tuning search and on a labelled validation set (next section).
- **FT-Transformer.**
  - It is unstable when data is scarce: capture at 500 quotes ranges from 0.350 to 0.486 across seeds.
  - It is the most expensive model: 209 minutes per run at 50,000 quotes.
  - On full data, one seed out of three handles the `Field7` shift badly (section C).
- **MLP, logistic regression and the transductive transformer** trail far behind at 500 and 2,000
  quotes. They catch up only with tens of thousands of quotes, which is exactly what a small business
  doesn't have.
- **Every model faces drift.** `Field7 = 2` goes from 0.05% of training quotes to 21% of test quotes, and
  the validation months show almost none of it. A model chosen on validation can still fail on the next
  months. A business would need to monitor its inputs over time, not only test once.

### Limits of this study

1. **The validation set favours the tuned models.** XGBoost and the neural models use 20,138 labelled
   validation quotes, for early stopping and for choosing settings (section B). A business with 500
   labelled quotes would not have them. This favours the tuned models over TabPFN, so it biases the
   comparison *against* the claim, and the claim still did not hold at 2,000. **[decide]** How strongly
   to frame this as "XGBoost had an advantage TabPFN didn't use".
2. **Three seeds.** These are enough to see a consistent direction, not enough for strong statistical
   claims. TabReD uses 15.
3. **No bootstrap intervals for TabPFN and XGBoost.** Their sweeps ran before per-quote scores were
   saved, so we compare seed by seed instead of resampling test quotes.
4. **One dataset and one cutoff.** Homesite is one insurer, and the 10% cutoff sits close to the
   ceiling.
5. **Hardware.** A 10 GB GPU slice capped TabPFN's context at 50,000 quotes, and it ruled out a
   full-data search for the neural models.

### What we would test next

1. **A realistic small-data protocol.** Give every model the same budget of labelled quotes, for
   example 500 split into training and validation, so no model selects on 20,000 extra labels. This is
   the test that best matches a small business. Since TabPFN needs no validation data, we would expect
   its advantage to grow, but that is untested.
2. **Tighter cutoffs** (top 1–5%), where the ceiling is not binding. These would be chosen after seeing
   our results, so they would have to be reported as exploratory.
3. **Paired bootstrap intervals** on the test quotes, now that every run saves its scores.
4. **More seeds and more datasets**, starting with TabReD's other time-split tasks.
5. **Drift handling**: retraining on recent months, or flagging inputs that shift between the training
   and scoring periods.

### What this means in practice

- **With a few hundred labelled quotes, TabPFN gives a better overall ranking with no tuning.**
- **For the top-10% call list,** a tuned XGBoost is just as good from about 2,000 quotes, and it has no
  licence restriction.
- **Neither result replaces watching for drift.** The months a model is used on can differ from the
  months it learned from.
