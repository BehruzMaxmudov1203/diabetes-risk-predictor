# Statistical evaluation

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed.

## Paired bootstrap of frozen holdout predictions

Each of 10,000 bootstrap draws independently sampled 154 rows with replacement using NumPy's default RNG with seed 2026. Each sampled row carries its recorded label, frozen predicted label, and frozen decision margin together. Bounds are the 2.5th and 97.5th percentiles of the valid metric draws. ROC-AUC and average precision exclude single-class draws by design. Precision and recall exclude draws with zero denominators. Macro F1 uses both class labels and a zero contribution for an undefined class F1.

| Metric | Frozen estimate | 95% percentile interval | Valid draws |
| --- | --- | --- | --- |
| Macro F1 | 0.6651 | [0.5845, 0.7422] | 10,000 |
| ROC-AUC | 0.8130 | [0.7419, 0.8757] | 10,000 |
| Average precision | 0.6733 | [0.5448, 0.7950] | 10,000 |
| Outcome 1 precision | 0.6000 | [0.4510, 0.7419] | 10,000 |
| Outcome 1 recall | 0.5000 | [0.3673, 0.6346] | 10,000 |
| Outcome 0 precision | 0.7523 | [0.6667, 0.8319] | 10,000 |
| Outcome 0 recall | 0.8200 | [0.7419, 0.8932] | 10,000 |

These intervals reflect row-resampling variation conditional on the frozen predictions and assume exchangeable rows. They do not account for model-fitting and selection variation, possible repeated participants, earlier holdout inspection, or shifts to other cohorts. The sample has 154 rows and 54 Outcome 1 records. Several intervals are wide, and 10,000 Monte Carlo draws cannot add observations or resolve the prior-inspection limitation.

## Development-only calibration experiment

Both mappings were evaluated on the same five development outer validation folds. The native output is Logistic Regression's usual logistic transformation for class 1. Sigmoid calibration used four shuffled stratified inner folds on each outer training split. The sigmoid was fitted to inner out-of-fold scores, and the base estimator was refitted within that outer training split. Outer validation observations served only to score the two mappings. These outer folds were also used in Stage 1 model selection, so the calibration comparison is exploratory.

| Development OOF mapping | Brier score | Log loss | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- |
| Native logistic output | 0.1503 | 0.4641 | 0.8440 | 0.7231 |
| Nested sigmoid | 0.1507 | 0.4647 | 0.8439 | 0.7231 |

| Outer fold | Native Brier | Sigmoid Brier | Native log loss | Sigmoid log loss |
| --- | --- | --- | --- | --- |
| 1 | 0.1411 | 0.1415 | 0.4266 | 0.4300 |
| 2 | 0.1573 | 0.1575 | 0.5088 | 0.4998 |
| 3 | 0.1393 | 0.1415 | 0.4332 | 0.4419 |
| 4 | 0.1495 | 0.1499 | 0.4545 | 0.4576 |
| 5 | 0.1643 | 0.1633 | 0.4976 | 0.4948 |

| Mapping | Bin | Count | Mean output | Observed Outcome 1 fraction |
| --- | --- | --- | --- | --- |
| Native logistic output | 0.0–0.2 | 246 | 0.0949 | 0.0935 |
| Native logistic output | 0.2–0.4 | 156 | 0.2853 | 0.2885 |
| Native logistic output | 0.4–0.6 | 75 | 0.4871 | 0.5467 |
| Native logistic output | 0.6–0.8 | 69 | 0.7073 | 0.6812 |
| Native logistic output | 0.8–1.0 | 68 | 0.8870 | 0.8529 |
| Nested sigmoid | 0.0–0.2 | 234 | 0.1039 | 0.0897 |
| Nested sigmoid | 0.2–0.4 | 172 | 0.2876 | 0.2791 |
| Nested sigmoid | 0.4–0.6 | 77 | 0.4843 | 0.5325 |
| Nested sigmoid | 0.6–0.8 | 78 | 0.7010 | 0.7308 |
| Nested sigmoid | 0.8–1.0 | 53 | 0.8796 | 0.8868 |

The [reliability diagram](calibration_reliability.png) uses five equal-width bins over [0, 1]. The right edge belongs to the next bin, with 1 included in the last bin. Brier score and log loss summarize probability forecast quality, with lower values preferred. They depend on both calibration and discrimination. ROC-AUC and average precision summarize ranking and do not establish calibration. [Scikit-learn probability calibration guide](https://scikit-learn.org/stable/modules/calibration)

The nested sigmoid changed pooled Brier score by +0.0004 and pooled log loss by +0.0007. The comparison does not establish reliable calibration. The results are close, the smaller bins carry sampling uncertainty, and there is no fresh validation cohort. The probability mappings are analysis-only outputs for the historical dataset label. Inference continues to emit the signed decision margin, which is not a probability.
