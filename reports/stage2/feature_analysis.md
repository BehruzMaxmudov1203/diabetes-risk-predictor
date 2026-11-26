# Feature analysis

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed. Feature analysis used development data and the coefficients of the frozen development-fit pipeline.

## Logistic Regression coefficients

Each fitted training pipeline recoded five zero sentinels, applied median imputation, and standardized the resulting features before fitting the classifier. A coefficient describes how the model margin changes with one fitted training SD of the imputed feature, holding the other transformed inputs fixed. Fold coefficients use the corresponding fold's own scale. Fold SD describes observed variation across five fitted models. Coefficients are model associations and do not establish causal effects or changes in medical risk.

| Feature | Frozen coefficient | Development scale | Development missing | Fold coefficient mean ± SD |
| --- | --- | --- | --- | --- |
| Pregnancies | 0.3774 | 3.3114 | 0 | 0.3746 ± 0.0404 |
| Glucose | 1.1826 | 29.9794 | 4 | 1.1816 ± 0.0696 |
| BloodPressure | -0.0441 | 12.2651 | 23 | -0.0416 ± 0.0341 |
| SkinThickness | 0.0283 | 8.8846 | 175 | 0.0362 ± 0.0723 |
| Insulin | -0.0661 | 78.7006 | 290 | -0.0695 ± 0.0696 |
| BMI | 0.6887 | 6.8186 | 9 | 0.6838 ± 0.0458 |
| DiabetesPedigreeFunction | 0.2333 | 0.3300 | 0 | 0.2325 ± 0.0436 |
| Age | 0.1478 | 11.8238 | 0 | 0.1471 ± 0.0485 |

## Validation-fold permutation importance

Each fold used its fitted pipeline to measure ROC-AUC on its untouched development validation rows. Each raw feature was shuffled 20 times within those rows, and the drop in ROC-AUC was measured against the unshuffled predictions. The same permutations were used for comparisons within each fold. Three predefined pairs were shuffled jointly using a common row order within each pair, preserving the pair's internal relationship. The table equally weights fold-level mean drops. The SD is population SD across folds and is not a confidence interval. [Scikit-learn guide to permutation importance](https://scikit-learn.org/stable/modules/permutation_importance)

| Permuted feature or pair | Fold ROC-AUC drops | Mean drop ± fold SD |
| --- | --- | --- |
| Pregnancies | 0.0114, 0.0212, 0.0109, 0.0235, 0.0216 | 0.0177 ± 0.0054 |
| Glucose | 0.1946, 0.1877, 0.2017, 0.2257, 0.1901 | 0.1999 ± 0.0137 |
| BloodPressure | -0.0010, 0.0002, -0.0005, 0.0009, 0.0001 | -0.0000 ± 0.0006 |
| SkinThickness | -0.0002, -0.0008, 0.0001, -0.0012, -0.0049 | -0.0014 ± 0.0018 |
| Insulin | 0.0017, -0.0000, -0.0002, 0.0010, -0.0085 | -0.0012 ± 0.0037 |
| BMI | 0.0698, 0.0754, 0.0617, 0.0356, 0.0536 | 0.0592 ± 0.0139 |
| DiabetesPedigreeFunction | 0.0064, 0.0159, 0.0006, 0.0078, 0.0163 | 0.0094 ± 0.0060 |
| Age | -0.0000, 0.0037, 0.0055, 0.0092, 0.0012 | 0.0039 ± 0.0033 |
| Pregnancies + Age | 0.0212, 0.0323, 0.0225, 0.0410, 0.0272 | 0.0288 ± 0.0072 |
| BMI + SkinThickness | 0.0737, 0.0666, 0.0602, 0.0401, 0.0597 | 0.0601 ± 0.0112 |
| Glucose + Insulin | 0.1904, 0.1879, 0.1962, 0.2175, 0.1611 | 0.1906 ± 0.0181 |

The largest mean single-feature drops were for Glucose (0.1999) and BMI (0.0592). Near-zero or negative drops describe the measured response to shuffling in this pipeline and these validation folds.

## Sensitivity to correlated predictors

| Predefined pair | Development rows with both observed | Spearman correlation |
| --- | --- | --- |
| Pregnancies + Age | 614 | 0.6071 |
| BMI + SkinThickness | 437 | 0.6757 |
| Glucose + Insulin | 323 | 0.6685 |

Spearman correlations use jointly observed development values after sentinel conversion, before imputation. Comparing single and joint shuffles illustrates how related features can share predictive information or affect the model together. Joint drops are not additive and marginal shuffles can create unusual feature combinations. Shuffling a raw feature also shuffles its missingness pattern. Median imputation compresses variation, especially for insulin and skin thickness. The results depend on the fitted model, the preprocessing, and the available measurements. No feature was selected or removed.
