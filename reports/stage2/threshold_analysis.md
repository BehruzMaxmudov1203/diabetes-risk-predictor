# Decision threshold analysis

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed.

The analysis used 614 out-of-fold development margins. Each row was scored by a fresh clone of the Stage 1 Logistic Regression pipeline fitted on the other four development folds. The comparison thresholds were fixed before analysis at −0.5, 0, and +0.5 on the signed decision-margin scale. A row is predicted as Outcome 1 when its margin exceeds the threshold. A margin equal to the threshold maps to Outcome 0, matching the default binary Logistic Regression rule at 0.

| Threshold | Precision (Outcome 1) | Recall (Outcome 1) | Specificity | F1 (Outcome 1) | Macro F1 | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- |
| -0.5 | 0.6773 | 0.6963 | 0.8225 | 0.6866 | 0.7577 | `[[329, 71], [65, 149]]` |
| +0.0 | 0.7593 | 0.5748 | 0.9025 | 0.6543 | 0.7508 | `[[361, 39], [91, 123]]` |
| +0.5 | 0.8015 | 0.4907 | 0.9350 | 0.6087 | 0.7279 | `[[374, 26], [109, 105]]` |

Specificity is Outcome 0 recall. Confusion matrices use recorded labels for rows and predicted labels for columns in order 0, 1. Metrics here pool all out-of-fold predictions. Stage 1 model selection used the mean of five fold scores. The [development curves](development_thresholds.png) show the precision–recall trade-off and performance across all resulting decision rules. The standard precision–recall curve enumerates thresholds with the inclusive comparison used by scikit-learn. The margin-performance panel uses the strict comparison in the table.

The comparison illustrates trade-offs and supplies no threshold-selection rule. No alternative threshold was adopted or evaluated on the Stage 1 holdout. An operating threshold would require a defined use and defensible error costs. Neither is established for this educational dataset, and the margin is not a probability.
