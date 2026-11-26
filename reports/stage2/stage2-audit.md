# Stage 2 audit

## Preservation and scope

Read the complete [Stage 1 audit](../stage1-audit.md) and inspected both manifests, both metrics files, the frozen prediction CSVs, serialized pipelines, figures, the saved notebook, and the validation and inference code. Recorded SHA-256 checksums of the 32 existing workspace files before editing. At the end of the local Stage 2 analysis, README was the only pre-existing file with changed bytes. The original backup (`backups/stage1-original.tar.gz` in the local workspace) still has SHA-256 `c3c95a01d31df48452e9da74c035e7a79a8cca50645611160e1bec58b762607d`, and the dataset SHA-256 remains `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`. Both frozen Stage 1 runs and a fresh Stage 1 replay matched byte for byte.

The Stage 1 holdout may overlap records previously inspected during legacy model selection. Its frozen predictions provide historical benchmark evidence. External validation has not been performed. Stage 2 used these predictions only for descriptive uncertainty and age-group summaries. All threshold comparisons, calibration fits, and model-dependent feature analysis used development rows. No alternative threshold, probability mapping, or feature change was adopted.

## Findings

### Statistical uncertainty

Paired percentile bootstrap intervals use 10,000 fixed-seed draws of the 154 frozen holdout rows. All 10,000 draws were valid for each full-holdout metric. The [statistical report](statistical_evaluation.md) describes the treatment of undefined draws.

| Metric | Estimate | 95% percentile interval |
| --- | ---: | --- |
| Macro F1 | 0.6651 | [0.5845, 0.7422] |
| ROC-AUC | 0.8130 | [0.7419, 0.8757] |
| Average precision | 0.6733 | [0.5448, 0.7950] |
| Outcome 1 precision | 0.6000 | [0.4510, 0.7419] |
| Outcome 1 recall | 0.5000 | [0.3673, 0.6346] |
| Outcome 0 precision | 0.7523 | [0.6667, 0.8319] |
| Outcome 0 recall | 0.8200 | [0.7419, 0.8932] |

### Thresholds and calibration

The threshold comparison pooled 614 out-of-fold development margins at three predeclared points. Lowering the illustrative threshold from 0 to −0.5 increased Outcome 1 recall from 0.5748 to 0.6963 and decreased specificity from 0.9025 to 0.8225. At +0.5, recall was 0.4907 and specificity was 0.9350. The CLI still uses the Stage 1 decision rule. [Threshold table and confusion matrices](threshold_analysis.md) · [Development curves](development_thresholds.png)

In the nested development-only calibration experiment, native logistic output yielded Brier score 0.1503 and log loss 0.4641. Sigmoid calibration yielded 0.1507 and 0.4647, respectively. The results provide no evidence of improved probability forecast quality from this method on these development folds. The existing inference score is a signed decision margin for the historical label. [Calibration methods and results](statistical_evaluation.md#development-only-calibration-experiment) · [Reliability diagram](calibration_reliability.png)

### Features, age groups, and inputs

Glucose and BMI had the largest mean single-feature permutation drops in validation-fold ROC-AUC, at 0.1999 and 0.0592. The jointly shuffled BMI and skin-thickness pair had a mean drop of 0.0601. The fitted coefficients and permutation results characterize this model, with sensitivity to related predictors and missingness. [Feature analysis](feature_analysis.md)

The 21–29, 30–49, and 50+ age groups had 85, 54, and 15 frozen holdout rows. The 50+ group had six Outcome 1 records, and its Outcome 1 recall bootstrap interval spanned 0.0000 to 1.0000. With this sample, subgroup differences cannot establish fairness or generalizability. [Age-group counts and uncertainty](subgroup_analysis.md)

Synthetic inputs exercised all eight fields on the exact frozen pipeline. Ten invalid cases failed with the expected API error. Zero pregnancies remained valid and the result matched direct pipeline inference. Explicitly missing measurements matched their zero-sentinel equivalents, and reversing key order produced identical results. The CLI also returned exit 2 for a nonfinite glucose value. [Robustness report](robustness_report.md)

## Commands and outputs

Executed from the repository root, with CPython 3.12.10 on macOS x86-64. The commands that import Matplotlib used the writable Stage 1 font cache via `MPLCONFIGDIR=/tmp/diabetes-matplotlib`. Execution used `PYTHONDONTWRITEBYTECODE=1` to avoid adding interpreter cache files. The main commands were

```bash
python3 --version
uname -sm
python3 -m pip --disable-pip-version-check --no-cache-dir check
shasum -a 256 backups/* data/diabetes.csv reports/run-*/*
diff -qr reports/run-1 reports/run-2
export MPLCONFIGDIR=/tmp/diabetes-matplotlib
export PYTHONDONTWRITEBYTECODE=1
python3 -m src.stage2 --output /tmp/diabetes-stage2-check
python3 -m src.train --data data/diabetes.csv --output /tmp/diabetes-stage2-stage1-replay
diff -qr reports/run-1 /tmp/diabetes-stage2-stage1-replay
cmp reports/run-1/manifest.json /tmp/diabetes-stage2-stage1-replay/manifest.json
mktemp -d /tmp/diabetes-stage2.XXXXXX
python3 -m src.stage2 --output /tmp/diabetes-stage2.Q9DKQL/run-1
python3 -m src.stage2 --output /tmp/diabetes-stage2.Q9DKQL/run-2
diff -qr /tmp/diabetes-stage2.Q9DKQL/run-1 /tmp/diabetes-stage2.Q9DKQL/run-2
shasum -a 256 /tmp/diabetes-stage2.Q9DKQL/run-1/*
python3 -m src.predict --model reports/run-1/pipeline.joblib --pregnancies 0 --glucose 175 --bp 78 --skin missing --insulin 120 --bmi 34.2 --dpf 0.58 --age 46
python3 -m src.predict --model reports/run-1/pipeline.joblib --pregnancies 0 --glucose nan --bp 78 --skin missing --insulin 120 --bmi 34.2 --dpf 0.58 --age 46
python3 -m unittest discover -s tests -v
git status --short
```

| Check | Output |
| --- | --- |
| Python and dependency inspection | Python 3.12.10, Darwin x86_64. `pip check` reported no broken requirements. |
| Pre- and post-analysis Python SHA-256 checks | All 32 pre-existing files had the same bytes before the README edit. The final check confirmed README was the only changed pre-existing file. |
| Initial Stage 2 run | Completed the four analyses and the inference checks. Used to review the report text and bin-edge specification before the final comparison. |
| Stage 1 replay | Selected Logistic Regression. It reproduced holdout macro F1 0.6651, ROC-AUC 0.8130, average precision 0.6733, and confusion matrix `[[82,18],[27,27]]`. `diff` and `cmp` returned 0 with no output. |
| Stage 2 run 1 and run 2 | Both exited successfully. Each verified Stage 1, resampled 154 frozen rows per draw, and produced 614 development out-of-fold predictions. |
| Stage 2 comparison | `diff -qr` returned 0 with no output. An independent Python byte and SHA-256 comparison verified every artifact before copying run 1 to this directory. |
| Stage 1 inference CLI | The valid example returned `{"predicted_outcome": 1, "model_score": 1.1971464530318419, "score_kind": "class_1_decision_margin"}`. With `--glucose nan`, it returned exit 2 and `Glucose must be a finite number`. |
| Test suite | The first full invocation exposed a new test fixture attribute named `run` that shadowed the test runner's method. Renaming the fixture fixed the test harness. All 20 tests passed on the subsequent invocation in 26.521 seconds. |
| `git status --short` | Exit 128. The local snapshot has no Git metadata, so file changes were verified by checksum and inventory. |

## Reproducibility

All ten files from the original independent Stage 2 processes matched byte for byte. Their common manifest SHA-256 was `e4e7e9129966eea9b9343186c6d70009556b2808c631caa3c550659fac20dff6`. The manifest records the other nine hashes, the input checksums, code hashes, dependencies, split-related settings, and resampling seeds. This audit is maintained outside the generated outputs. [Current Stage 2 manifest](manifest.json)

Bootstrap resampling, inner calibration splits, and feature permutations used fixed seeds. Development fits and validation used one thread, with stable ordering for tied scores. The generated files omit runtime timestamps and temporary directory paths. No nondeterminism was observed in this environment. Different numeric libraries, OS builds, or fonts could affect numerical rounding or rendered image bytes. A fresh dependency installation and cross-platform reproduction were outside these checks. Stage 2 ran with the installed pinned environment, and no environment blocker remained.

Before publication, a fresh Git checkout was used to verify `python3 -m src.stage2` without the local backup. The runner verifies both frozen Stage 1 runs in every checkout and checks the backup when present. The new run reproduced the nine analysis files byte for byte. The published manifest hash is `9b262a6506eae8e092e9bc69193b2663ff3eeff867938a4fcba9fa4b22f30fde`, reflecting only the updated runner code hash.

## File inventory

| Status | Files |
| --- | --- |
| Added source | `src/stage2.py`, `src/stage2_development.py`, `src/stage2_statistics.py`, `src/stage2_reports.py` |
| Added tests | `tests/test_stage2.py` |
| Added reports under `reports/stage2/` | `statistical_evaluation.md`, `threshold_analysis.md`, `feature_analysis.md`, `subgroup_analysis.md`, `robustness_report.md`, `stage2-audit.md` |
| Added evidence under `reports/stage2/` | `analysis.json`, `manifest.json`, `development_oof.csv`, `development_thresholds.png`, `calibration_reliability.png` |
| Modified after analysis | `README.md` documents Stage 2 and the earlier holdout inspection limitation. |
| Retained byte for byte | Both Stage 1 run directories, Stage 1 audit, Stage 1 notebook, Stage 1 source and tests, environment pins, original backup, dataset, license, ignore file, and all legacy figures. |

## Remaining limitations

- The fixed holdout has 154 rows from the historical cohort, including 54 Outcome 1 rows. Bootstrap intervals quantify conditional variation on these frozen predictions. They do not address earlier inspection, uncertainty from model selection, participant dependence, or distribution shift.
- The development outer folds were used to select Logistic Regression in Stage 1. The threshold, calibration, and permutation results reuse that split and are exploratory. No operating objective, error-cost model, prospective sample, or external validation has been established.
- The file lacks participant identifiers and measurement dates, and several predictors have substantial missingness. Permuting observed inputs can produce atypical combinations, and median imputation can obscure variation. Coefficients and feature importance cannot establish causality.
- The historical population is Pima women aged at least 21, and the bundled dataset's redistribution rights remain unverified. This is an educational research project. It is not intended for diagnosis, screening, treatment, or clinical decisions.
