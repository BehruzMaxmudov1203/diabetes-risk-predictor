# Diabetes Risk Predictor

This educational machine-learning research project predicts the historical binary `Outcome` label in the Pima Indians Diabetes dataset. The prediction refers only to that dataset label and carries no diagnostic interpretation. The project is **not intended for diagnosis, screening, treatment, or clinical decisions**.

## Reproduce the benchmark

Use CPython **3.12.10** and run from the repository root. The [requirements file](requirements.txt) pins the benchmark and notebook dependencies, including transitive dependencies. The recorded runs used macOS on x86-64.

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.train --data data/diabetes.csv --output reports/reproduction
```

Choose a fresh output directory for each run. Training requires a local CSV and reports an error if it is missing. The output includes a fitted `pipeline.joblib`, a manifest with hashes and row splits, JSON metrics, holdout predictions, and PNG figures rendered from the recorded metrics and predictions. Review the [notebook](Diabetes_diagnosis.ipynb) for the fold scores and plots, and the [Stage 1 report](reports/stage1-audit.md) for the audit and run comparison. The notebook displays the saved run by default and can start the same benchmark with its `RUN_NEW` option.

## Dataset and data contract

The local CSV contains 768 rows, eight numeric predictors, and one binary target. There are 500 rows labeled `Outcome = 0` and 268 labeled `Outcome = 1`. The historical cohort comprises women of Pima heritage aged 21 or older living near Phoenix, Arizona. NIDDK collected the original data. Vincent Sigillito donated the historical database to the UCI archive. The acquisition path of this repository's CSV is unverified. [Smith et al. (1988)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/) · [Historical dataset documentation](https://search.r-project.org/CRAN/refmans/mlbench/help/PimaIndiansDiabetes.html) · [Archived UCI dataset description](https://wisostat.uni-koeln.de/fileadmin/sites/statistik/Datenportal/data_descriptions/diabetes.pdf)

Redistribution rights for the bundled CSV remain unverified. The `mlbench` maintainers report that they and UCI stopped distributing the original data after concerns about informed consent. The repository's MIT license covers the software and its associated documentation. [Current mlbench documentation](https://cran.r-universe.dev/mlbench/doc/manual.html#synthetic-diabetes-database) · [MIT license](LICENSE)

SHA-256 of `data/diabetes.csv` is `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`.

| Predictor | Recorded measurement | Accepted bounds | Raw missing | Missing after zero conversion | Missing after imputation |
| --- | --- | ---: | ---: | ---: | ---: |
| `Pregnancies` | Number of pregnancies | 0–30, whole number | 0 | 0 | 0 |
| `Glucose` | Two-hour oral glucose tolerance test plasma glucose | 1–500 | 0 | 5 | 0 |
| `BloodPressure` | Diastolic blood pressure, mm Hg | 1–200 | 0 | 35 | 0 |
| `SkinThickness` | Triceps skinfold thickness, mm | 1–150 | 0 | 227 | 0 |
| `Insulin` | Two-hour serum insulin, µU/mL | 1–1500 | 0 | 374 | 0 |
| `BMI` | Body mass index, kg/m² | 1–100 | 0 | 11 | 0 |
| `DiabetesPedigreeFunction` | Diabetes pedigree function | 0–5 | 0 | 0 | 0 |
| `Age` | Age in years | 21–120, whole number | 0 | 0 | 0 |

The bounds are fixed project input checks and carry no clinical interpretation. Glucose, blood pressure, skin thickness, insulin, and BMI also accept zero or an explicit missing value. The fitted pipeline converts those zero sentinels to missing and uses learned medians for those entries. Zero pregnancies is valid in all 111 rows where it occurs. The binary `Outcome` column is kept out of preprocessing.

## Evaluation

The benchmark uses a stratified 80/20 development/holdout split with seed 42. Five shuffled stratified folds on the 614 development rows compare a most-frequent Dummy baseline, Logistic Regression, Random Forest, and Support Vector Classifier. Each training fold fits its own median imputer and scaler inside the candidate's pipeline. Highest mean CV macro F1 determines the winner. Mean CV ROC-AUC breaks a tie, followed by candidate order for an exact tie. Candidate hyperparameters are fixed. Only the winner is refitted on the full development data and evaluated on the 154-row holdout.

| Candidate | CV macro F1, mean ± SD | CV ROC-AUC, mean ± SD |
| --- | ---: | ---: |
| Dummy | 0.3945 ± 0.0008 | 0.5000 ± 0.0000 |
| **Logistic Regression** | **0.7509 ± 0.0194** | **0.8434 ± 0.0185** |
| Random Forest | 0.7294 ± 0.0155 | 0.8154 ± 0.0230 |
| Support Vector Classifier | 0.7439 ± 0.0110 | 0.8333 ± 0.0228 |

The selected Logistic Regression pipeline achieved **0.6651 macro F1**, **0.8130 ROC-AUC**, and **0.6733 average precision** on the holdout. It recovered 27 of the 54 records labeled `Outcome = 1`. ROC-AUC measures ranking across thresholds and does not guarantee optimal discrimination. The holdout is small, drawn from the same historical cohort, and has no external, temporal, or participant-level validation. The CSV has no measurement dates or patient identifiers, so it cannot establish measurement timing or participant independence. Coefficients or feature importance describe a fitted model's associations and cannot establish a causal effect. [Full recorded metrics](reports/run-1/metrics.json) · [Holdout figure](reports/run-1/holdout_evaluation.png)

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its metrics are historical benchmark evidence, and external validation has not been performed.

## Stage 2 reliability analysis

Stage 2 estimates uncertainty from the frozen holdout predictions and uses development folds to study threshold trade-offs, sigmoid calibration, and feature dependence. The age-group analysis is exploratory. The default threshold and inference interface remain in use. Sigmoid calibration was evaluated for the historical label and was not adopted.

```bash
python -m src.stage2 --output reports/stage2-reproduction
```

Use a fresh output directory. The reproduction command verifies the frozen Stage 1 artifacts included in the repository. When the original audit backup is present locally, it verifies that archive too. [Statistical evaluation and calibration](reports/stage2/statistical_evaluation.md) · [Threshold analysis](reports/stage2/threshold_analysis.md) · [Feature analysis](reports/stage2/feature_analysis.md) · [Age-group analysis](reports/stage2/subgroup_analysis.md) · [Robustness report](reports/stage2/robustness_report.md) · [Stage 2 audit](reports/stage2/stage2-audit.md)

## Run inference on a raw example

Pass all eight fields. Use the literal `missing` for an unavailable glucose, blood pressure, skin thickness, insulin, or BMI measurement. Other missing fields, nonnumeric or nonfinite values, and values outside the documented bounds are rejected. Load only a pipeline file from a trusted source.

```bash
python -m src.predict --model reports/run-1/pipeline.joblib \
  --pregnancies 0 --glucose 175 --bp 78 --skin missing \
  --insulin 120 --bmi 34.2 --dpf 0.58 --age 46
```

`predicted_outcome` is the fitted classifier's predicted historical label. `model_score` is a signed decision margin for the saved Logistic Regression model. Higher scores rank examples toward `Outcome = 1`. The decision margin is not a probability.
