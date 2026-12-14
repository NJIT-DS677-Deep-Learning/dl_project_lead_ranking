TabPFN minus each XGBoost, test months. Mean over seeds; 95% bootstrap interval over seeds and test
quotes (2,000 resamples); one-sided sign test over seeds. The pass rule applies to top-10% capture
against `xgboost_cv`; ROC AUC is exploratory.

| Quotes | Against | Seeds | Capture: mean [95% CI] | Seeds ahead (p) | ROC AUC: mean [95% CI] | Verdict |
|---:|---|---:|---|---|---|---|
| 500 | `xgboost_cv` | 10 | +0.0121 [-0.0098, +0.0274] | 9 of 10 (p = 0.011) | +0.0182 [+0.0123, +0.0234] | claim does not hold |
| 500 | `xgboost` | 10 | +0.0062 [-0.0134, +0.0188] | 8 of 10 (p = 0.055) | +0.0134 [+0.0089, +0.0166] | reference |
| 2,000 | `xgboost_cv` | 10 | +0.0019 [-0.0006, +0.0049] | 7 of 10 (p = 0.172) | +0.0118 [+0.0099, +0.0138] | claim does not hold |
| 2,000 | `xgboost` | 10 | +0.0000 [-0.0027, +0.0033] | 4 of 10 (p = 0.828) | +0.0094 [+0.0081, +0.0109] | reference |
