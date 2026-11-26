# Exploratory age-group analysis

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed.

Age groups were fixed before performance calculations at 21–29, 30–49, and 50+. Counts below are followed by counts for Outcome 0 and Outcome 1. A frozen holdout subgroup is flagged as small when it has fewer than 30 rows or fewer than 10 observations of either class.

| Age group | All n (0 / 1) | Development n (0 / 1) | Frozen holdout n (0 / 1) | Small |
| --- | --- | --- | --- | --- |
| 21–29 | 396 (312 / 84) | 311 (243 / 68) | 85 (69 / 16) | No |
| 30–49 | 283 (142 / 141) | 229 (120 / 109) | 54 (22 / 32) | No |
| 50+ | 89 (46 / 43) | 74 (37 / 37) | 15 (9 / 6) | Yes |

Performance uses the existing Stage 1 predictions joined to age by the verified dataset row index. Each subgroup used 10,000 paired row-bootstrap draws within that subgroup. Single-class ROC-AUC draws and recall draws with no Outcome 1 rows are excluded. These are separate descriptive intervals without multiplicity correction.

| Age group | Frozen metric | Estimate | 95% percentile interval | Valid draws | Seed |
| --- | --- | --- | --- | --- | --- |
| 21–29 | Macro F1 | 0.6050 | [0.4738, 0.7298] | 10,000 | 2027 |
| 21–29 | ROC-AUC | 0.7699 | [0.6401, 0.8804] | 10,000 | 2027 |
| 21–29 | Outcome 1 recall | 0.3125 | [0.0833, 0.5556] | 10,000 | 2027 |
| 30–49 | Macro F1 | 0.6471 | [0.5159, 0.7750] | 10,000 | 2028 |
| 30–49 | ROC-AUC | 0.8111 | [0.6823, 0.9191] | 10,000 | 2028 |
| 30–49 | Outcome 1 recall | 0.5938 | [0.4242, 0.7632] | 10,000 | 2028 |
| 50+ | Macro F1 | 0.5249 | [0.2534, 0.7847] | 10,000 | 2029 |
| 50+ | ROC-AUC | 0.6296 | [0.3182, 0.9167] | 9,992 | 2029 |
| 50+ | Outcome 1 recall | 0.5000 | [0.0000, 1.0000] | 9,992 | 2029 |

The subgroup results are exploratory summaries of a small historical cohort. The estimates can change substantially with a few records. Differences can reflect class composition, sampling variation, measurement patterns, or other factors. The analysis does not support fairness, clinical validity, or generalizability claims.
