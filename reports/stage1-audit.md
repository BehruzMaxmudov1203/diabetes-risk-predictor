# Stage 1 audit and remediation

## Scope and preservation

The audit used the local repository snapshot. It had 13 files and no `.git` directory. Before editing any original file, the full tree was archived to the local file `backups/stage1-original.tar.gz`. All 13 extracted files were verified byte for byte. Archive SHA-256 is `c3c95a01d31df48452e9da74c035e7a79a8cca50645611160e1bec58b762607d`. Replacements and benchmark results were verified in a separate staging directory before copying them into the workspace. Stage 1 was completed locally.

## Initial findings

| Severity | Finding | Remediation |
| --- | --- | --- |
| High | `src/train.py` and notebook cell 4 computed medians on the entire CSV before the train/test split. | Separate the target and split raw rows first. Fit the imputer and scaler inside each training-fold pipeline. |
| High | `src/train.py` and notebook cell 8 ranked candidate models by holdout ROC-AUC. The README described five-fold CV, which neither implementation ran. Its ranking also disagreed with the saved notebook. | Select by five-fold development macro F1, breaking ties by development ROC-AUC. Refit the winner on development data and evaluate it once per run on the holdout. |
| High | The CLI printed a screening report with a predicted diagnosis and a probability percentage. The README and notebook made unsupported claims about deployment, costs, risk, and intervention. | Report the historical label and a named ranking score. State the intended educational use and remove clinical and causal interpretations from the current workflow. |
| High | Inference used separate estimator and scaler files, supplied several hard-coded measurement defaults, and omitted training's zero recoding and median handling. | Serialize one fitted pipeline and require all eight inputs. Explicitly missing measurements use the fitted training median where allowed. |
| Medium | A missing local CSV triggered a download in the training CLI, and the notebook always read an unpinned remote mirror. Neither path validated the exact schema or target. | Load and hash a local CSV, and fail on an absent file or invalid data. |
| Medium | Dependencies were lower-bounded, Python was unpinned, and there were no tests, benchmark manifests, or run comparisons. | Pin the environment, exercise the public training and inference entry points, and record complete benchmark outputs from two independent runs. |
| Medium | The CSV acquisition path and redistribution terms were undocumented. | Record the local byte hash, historical sources, and the uncertainty around this copy, including the reported withdrawal by earlier distributors. |

### Exact original inventory

| File | Inspection |
| --- | --- |
| `.gitignore` | Read ignore rules for environments, caches and output. |
| `Diabetes_diagnosis.ipynb` | Read all 13 cells and 10 saved outputs. Details below. |
| `LICENSE` | Read the MIT software license. |
| `README.md` | Read the workflow, metric table, inference example, and claims. |
| `requirements.txt` | Read all seven unpinned lower-bound dependencies. |
| `src/__init__.py` | Read the package metadata. |
| `src/train.py` | Read data loading, preprocessing, model selection, reporting, and serialization. |
| `src/predict.py` | Read feature handling, the separate scaler/model loading, and CLI output. |
| `data/diabetes.csv` | Parsed all 768 rows and checked schema, labels, ranges, zeros, missing values, and duplicates. |
| `assets/target_distribution.png` | Viewed and verified a 613 × 401 PNG, identical to notebook cell 6 output 2. |
| `assets/glucose_distribution.png` | Viewed and verified an 875 × 479 PNG, identical to notebook cell 6 output 3. |
| `assets/feature_importance.png` | Viewed and verified a 1027 × 556 PNG, identical to notebook cell 10 output 2. |
| `assets/model_evaluation.png` | Viewed and verified a 1584 × 584 PNG, identical to notebook cell 12 output 1. |

No serialized model or scaler was present. The training source contained write paths for `models/best_diabetes_model.joblib` and `models/scaler.joblib`.

| Original cell | Content and saved outputs |
| --- | --- |
| 1 | Project scope and diagnostic labels, markdown. |
| 2 | Remote CSV load and `head()`. One table output with plain text, HTML, and editor viewer data. |
| 3 | Missing-value narrative, markdown. |
| 4 | Zero recoding and entire-table median imputation. One stream reporting zero remaining nulls. |
| 5 | EDA narrative, markdown. |
| 6 | Target count and glucose density plots. One plotting deprecation warning and two PNG displays. |
| 7 | Candidate model and ROC-AUC narrative, markdown. |
| 8 | Split, scale, train, and select by holdout ROC-AUC. A results stream reported Logistic Regression 0.8130, Random Forest 0.8179, and SVM 0.7964. A second stream showed an SVC probability deprecation warning. |
| 9 | Interpretability narrative, markdown. |
| 10 | Extra Logistic Regression fit and coefficient plot. One plotting warning and one PNG display. |
| 11 | Evaluation narrative, markdown. |
| 12 | Random Forest confusion matrix and ROC plot. One PNG display showed `[[87, 13], [21, 33]]` and ROC-AUC 0.818. |
| 13 | Conclusion, clinical claims, and proposed deployment, markdown. |

## Data and preprocessing

The local CSV has eight numeric predictors, a binary `Outcome`, no missing labels, no duplicate rows, and no duplicate predictor vectors. The label counts are 500 for Outcome 0 (65.1%) and 268 for Outcome 1 (34.9%). Development has 614 rows (400/214) and holdout has 154 rows (100/54). The SHA-256 is `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`.

| Predictor | Observed raw range | Raw zeros | Raw missing | Recoded missing, all / dev / holdout | Missing after imputation, all / dev / holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pregnancies | 0–17 | 111 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Glucose | 0–199 | 5 | 0 | 5 / 4 / 1 | 0 / 0 / 0 |
| BloodPressure | 0–122 | 35 | 0 | 35 / 23 / 12 | 0 / 0 / 0 |
| SkinThickness | 0–99 | 227 | 0 | 227 / 175 / 52 | 0 / 0 / 0 |
| Insulin | 0–846 | 374 | 0 | 374 / 290 / 84 | 0 / 0 / 0 |
| BMI | 0–67.1 | 11 | 0 | 11 / 9 / 2 | 0 / 0 / 0 |
| DiabetesPedigreeFunction | 0.078–2.42 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Age | 21–81 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |

There are 652 recoded cells across 376 rows. Counts after imputation use the selected pipeline fitted on development data. All 111 valid zero pregnancy counts survive zero recoding and imputation. The scaled representation is computed inside the pipeline.

The historical NIDDK data represent women of Pima heritage aged at least 21 who lived near Phoenix, Arizona. Vincent Sigillito donated the historical database to the UCI archive. The original scripts referenced the `anvarnarz/praktikum_datasets` GitHub mirror. That reference does not establish how the local bytes were obtained. The local CSV's redistribution rights remain unverified. The current `mlbench` manual reports that it and UCI stopped distributing the original data after concerns about informed consent. [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/) · [Archived UCI dataset description](https://wisostat.uni-koeln.de/fileadmin/sites/statistik/Datenportal/data_descriptions/diabetes.pdf) · [Current mlbench manual](https://cran.r-universe.dev/mlbench/doc/manual.html#synthetic-diabetes-database)

## Benchmark outcomes

Fold standard deviations are population SDs across the five folds. Selection used the full-precision values. The Dummy baseline always predicts the development-fold majority class.

| Candidate | Metric | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | Macro F1 | 0.3941 | 0.3941 | 0.3941 | 0.3941 | 0.3960 | 0.3945 ± 0.0008 |
| Dummy | ROC-AUC | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 ± 0.0000 |
| Logistic Regression | Macro F1 | 0.7447 | 0.7560 | 0.7840 | 0.7448 | 0.7249 | 0.7509 ± 0.0194 |
| Logistic Regression | ROC-AUC | 0.8669 | 0.8395 | 0.8512 | 0.8485 | 0.8107 | 0.8434 ± 0.0185 |
| Random Forest | Macro F1 | 0.7219 | 0.7073 | 0.7525 | 0.7256 | 0.7396 | 0.7294 ± 0.0155 |
| Random Forest | ROC-AUC | 0.8307 | 0.8153 | 0.8497 | 0.7874 | 0.7940 | 0.8154 ± 0.0230 |
| Support Vector Classifier | Macro F1 | 0.7404 | 0.7573 | 0.7525 | 0.7256 | 0.7438 | 0.7439 ± 0.0110 |
| Support Vector Classifier | ROC-AUC | 0.8250 | 0.8262 | 0.8741 | 0.8049 | 0.8363 | 0.8333 ± 0.0228 |

Both runs selected Logistic Regression. Holdout macro F1 was **0.6651**, ROC-AUC was **0.8130**, and average precision was **0.6733**. Both runs produced confusion matrix `[[82, 18], [27, 27]]`, with rows representing recorded labels and columns representing predicted labels, each in order 0 then 1.

| Outcome | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.7523 | 0.8200 | 0.7847 | 100 |
| 1 | 0.6000 | 0.5000 | 0.5455 | 54 |

## Commands and verification

The recorded runs used CPython 3.12.10 on macOS x86-64. The shell had restricted network and filesystem access. The first plotting import stalled during macOS font discovery with an empty cache, so verification used a writable temporary Matplotlib directory seeded with the host's existing font cache. A standalone Jupyter kernel was blocked at its ZeroMQ socket bind. All notebook cells were executed successfully with in-process IPython instead. Figures and metrics were checked against the recorded run. Early staged rehearsal runs preceded a plotting-only change that removed a deprecated CSV reader option. The model selection rules and fitted results were unchanged.

| Command or check | Observed result |
| --- | --- |
| Python `tarfile` archive and byte comparison | All 13 original files matched. |
| `shasum -a 256 data/diabetes.csv backups/stage1-original.tar.gz` | Matched the dataset and backup hashes above. |
| `git status --short` | The local snapshot had no Git metadata. |
| `python3 -m pip check` | No broken requirements found. |
| `python3 -m pip --disable-pip-version-check --no-cache-dir install --no-index --dry-run -r requirements.txt` | The existing Python environment satisfied the active pins. Clean installation from PyPI was unverified because the shell could not resolve `pypi.org`. |
| `python3 -m unittest discover -s tests -v` | 10 tests passed. Tests inspected fitted preprocessing in all 20 candidate folds, verified a single holdout evaluation using isolated rows, checked local-file and input validation, compared raw inference with serialized predictions, and checked reproducibility across processes. |
| `python3 -m src.train --data data/diabetes.csv --output reports/run-1` | Exit 0. Selected Logistic Regression and produced the CV and holdout results above. |
| `python3 -m src.train --data data/diabetes.csv --output reports/run-2` | Exit 0 in a separate process and output directory. Same result. |
| `diff -qr reports/run-1 reports/run-2` | Exit 0 with no output. |
| `shasum -a 256 reports/run-1/*` | Hashes listed below. The run-2 files and manifest hashes matched. |
| `python3 -m src.train --data data/absent.csv --output reports/missing-data-check` | Exit 2 with a missing-file error. No output directory was created. |
| `python3 -m src.predict --model reports/run-1/pipeline.joblib --pregnancies 0 --glucose 175 --bp 78 --skin missing --insulin 120 --bmi 34.2 --dpf 0.58 --age 46` | Exit 0. `{"predicted_outcome": 1, "model_score": 1.1971464530318419, "score_kind": "class_1_decision_margin"}` |
| In-process IPython execution and `nbformat.validate` | Four executable notebook cells passed. Both embedded PNGs matched run-1 byte for byte. Displayed CV and holdout metrics matched run-1 at the displayed precision. |
| Verification in the installed workspace | Matched all six run files and manifest hashes, checked raw-input inference against all 154 saved holdout predictions, matched both notebook PNGs, and verified the six retained original files against the backup. |

### Run comparison

All six files were byte-identical between [run 1](run-1/) and [run 2](run-2/). The files include 154 holdout predictions in identical row order, the full five-fold scores and splits, both figures, and the serialized pipeline.

| File in both runs | SHA-256 |
| --- | --- |
| `manifest.json` | `dc8fdf059b151d1ac51fbb32ee5d247a57754098fb64f780d70ce2318d53f220` |
| `metrics.json` | `8566001e74dd45884b3bc8b86b81279bca0d4b1ca4171a59e0811aca80acc9c9` |
| `holdout_predictions.csv` | `60f820c12ac5e7f2a0efe495df3e3e9d0cc9c920687aee930a4346ffc64e599e` |
| `pipeline.joblib` | `eda1056c99597b30bd1c6d2e2c00198ba12159f66d5320f27a4be7191e8a3e28` |
| `cv_scores.png` | `cf45e25487bd9a8d888d9e3b9e1040e44543731b2cada3731d673ecae85b09bc` |
| `holdout_evaluation.png` | `d042c36b5211e7b7cf1028e1a786b153816c0b061282822972f56845e9f4b28c` |

## Exact file changes and retention

| Status | Files |
| --- | --- |
| Replaced after verification | `README.md`, `Diabetes_diagnosis.ipynb`, `requirements.txt`, `src/__init__.py`, `src/train.py`, `src/predict.py` |
| Updated | `.gitignore` to ignore the local backup directory |
| Added code and environment pin | `.python-version`, `src/data.py`, `src/models.py`, `src/figures.py`, `tests/test_stage1.py` |
| Added audit and backup | `reports/stage1-audit.md`, `backups/stage1-original.tar.gz` |
| Added benchmark evidence | In each of `reports/run-1/` and `reports/run-2/`, added `manifest.json`, `metrics.json`, `holdout_predictions.csv`, `pipeline.joblib`, `cv_scores.png`, and `holdout_evaluation.png` |
| Retained original bytes in the workspace | `LICENSE`, `data/diabetes.csv`, `assets/target_distribution.png`, `assets/glucose_distribution.png`, `assets/feature_importance.png`, `assets/model_evaluation.png` |

The four legacy PNGs are proposed for removal from the active tree. The glucose plot uses the old whole-table imputation, the evaluation plot depicts the holdout-selected Random Forest, and the coefficient plot labels associations as increased risk. The target distribution duplicates the class counts in the current benchmark. The backup preserves all four. If permission to redistribute the dataset cannot be established, the bundled CSV is a candidate for exclusion from any public distribution. The benchmark can read an explicitly supplied local copy. Nothing was deleted from the original tree.

## Remaining limitations

- The holdout contains 154 records from a small historical cohort. The earlier repository used the same split fraction and seed, so the Stage 1 holdout may overlap records already used in legacy model selection. Repeated runs on the same holdout check reproducibility and add no independent validation.
- The CSV has no timestamps or participant identifiers. Temporal order, potential overlap between predictors and outcome ascertainment, and independence across participants cannot be verified. The benchmark tests prediction of the recorded outcome within this dataset.
- Insulin and skin thickness have substantial missingness. Median imputation erases some variation and leaves the causes of missingness untested. The input bounds are project guardrails, and the experiment has no external validation for other cohorts or measurement settings.
- The saved model score is a signed class-1 decision margin. No probability estimates are reported and no calibration was performed. ROC-AUC describes ranking and cannot guarantee discrimination in a new population or performance at an operating threshold.
- The selected model's CV lead over SVC is small relative to variation across folds. The benchmark did not estimate uncertainty in the difference or test the effect of a different split, threshold, or feature set.
- The project is for educational research. It is not for diagnosis, treatment, screening, or clinical decisions.
