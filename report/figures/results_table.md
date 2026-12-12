**Top-10% capture (test months)**, mean ± sd over seeds (n = 3 unless marked)

| Model | 500 | 2,000 | 10,000 | 50,000 | full 224,320 |
|---|---:|---:|---:|---:|---:|
| TabPFN | **0.481 ± 0.028** | 0.504 ± 0.001 | 0.510 ± 0.001 | 0.513 ± 0.001 | — |
| XGBoost (tuned) | 0.472 ± 0.021 | **0.508 ± 0.002** | **0.514 ± 0.001** | 0.515 ± 0.000 | **0.516 ± 0.000** |
| Transductive transformer | 0.272 ± 0.009 | 0.389 ± 0.002 | 0.496 ± 0.010 | 0.510 ± 0.004 | — |
| Logistic regression | 0.339 ± 0.019 | 0.453 ± 0.009 | 0.489 ± 0.009 | 0.493 ± 0.002 | — |
| MLP | 0.285 ± 0.004 | 0.435 ± 0.001 | 0.490 ± 0.007 | 0.511 ± 0.001 | 0.513 ± 0.000 |
| FT-Transformer | 0.435 ± 0.074 | 0.499 ± 0.003 | 0.508 ± 0.006 | **0.516 ± 0.000** | 0.513 ± 0.006 |

**ROC AUC (test months)**, mean ± sd over seeds (n = 3 unless marked)

| Model | 500 | 2,000 | 10,000 | 50,000 | full 224,320 |
|---|---:|---:|---:|---:|---:|
| TabPFN | **0.937 ± 0.004** | **0.951 ± 0.001** | **0.956 ± 0.001** | **0.959 ± 0.000** | — |
| XGBoost (tuned) | 0.920 ± 0.003 | 0.943 ± 0.000 | 0.951 ± 0.000 | 0.955 ± 0.001 | **0.960 ± 0.001** |
| Transductive transformer | 0.762 ± 0.013 | 0.855 ± 0.004 | 0.920 ± 0.011 | 0.937 ± 0.008 | — |
| Logistic regression | 0.843 ± 0.012 | 0.912 ± 0.001 | 0.929 ± 0.005 | 0.930 ± 0.002 | — |
| MLP | 0.777 ± 0.007 | 0.900 ± 0.003 | 0.927 ± 0.003 | 0.945 ± 0.001 | 0.950 ± 0.000 |
| FT-Transformer | 0.882 ± 0.035 | 0.940 ± 0.008 | 0.947 ± 0.002 | 0.958 ± 0.001 | 0.959 ± 0.007 |

The top-10% capture ceiling on the test months is 0.518: only that share of converters fits in the top 10% of quotes. Full-data runs are the replications; TabPFN, the transductive transformer and logistic regression have none.
