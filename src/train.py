"""Benchmark candidate pipelines and evaluate the selected model on a holdout."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

# Support both python -m src.train and the original python src/train.py entry point.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from threadpoolctl import threadpool_limits

from src.data import DEFAULT_DATA, FEATURES, ZERO_AS_MISSING, load_dataset, zero_to_missing
from src.figures import render_figures
from src.models import SEED, candidate_pipelines, model_scores


HOLDOUT_FRACTION = 0.2
FOLD_COUNT = 5
SELECTION_METRICS = ("macro_f1", "roc_auc")
BENCHMARK_FILES = ("data.py", "models.py", "train.py", "figures.py", "predict.py")


def require_observations(features, context):
    recoded = zero_to_missing(features)
    absent = recoded.columns[recoded.isna().all()]
    if len(absent):
        raise ValueError(f"{context} has no observations for: {', '.join(absent)}")


def select_model(features, outcome):
    """Fit and score candidates using only the supplied development rows."""
    if outcome.value_counts().min() < FOLD_COUNT or outcome.nunique() != 2:
        raise ValueError("Development data must have at least five rows of each class")
    splitter = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=SEED)
    folds = list(splitter.split(features, outcome))
    for fold, (train, _) in enumerate(folds, start=1):
        require_observations(features.iloc[train], f"Fold {fold} training data")

    candidates = candidate_pipelines()
    cv = {}
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline, features, outcome,
            scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc"},
            cv=folds, n_jobs=1, error_score="raise",
        )
        cv[name] = {}
        for metric in SELECTION_METRICS:
            values = scores[f"test_{metric}"]
            cv[name][metric] = {
                "folds": values.tolist(),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
            }

    # max preserves declaration order for an exact tie on both metrics.
    selected = max(cv, key=lambda name: tuple(cv[name][metric]["mean"] for metric in SELECTION_METRICS))
    fitted = candidates[selected].fit(features, outcome)
    validation_rows = [features.index[validation].tolist() for _, validation in folds]
    return selected, fitted, cv, validation_rows


def evaluate_holdout(fitted, features, outcome):
    predicted = fitted.predict(features)
    scores, score_kind = model_scores(fitted, features)
    report = classification_report(outcome, predicted, labels=[0, 1], output_dict=True, zero_division=0)
    holdout = {
        "macro_f1": f1_score(outcome, predicted, average="macro"),
        "per_class": {label: report[label] for label in ("0", "1")},
        "confusion_matrix": confusion_matrix(outcome, predicted, labels=[0, 1]).tolist(),
        "roc_auc": roc_auc_score(outcome, scores),
        "average_precision": average_precision_score(outcome, scores),
        "score_kind": score_kind,
    }
    predictions = zip(features.index, outcome, predicted, scores, strict=True)
    return holdout, list(predictions)


def data_summary(features, outcome, fitted):
    recoded = zero_to_missing(features)
    after_imputation = fitted[:-2].transform(features)
    return {
        "rows": len(features),
        "labels": {str(label): int((outcome == label).sum()) for label in (0, 1)},
        "raw_missing": features.isna().sum().to_dict(),
        "raw_zeros": features.eq(0).sum().to_dict(),
        "missing_after_zero_conversion": recoded.isna().sum().to_dict(),
        "missing_after_imputation": dict(zip(FEATURES, np.isnan(after_imputation).sum(axis=0).tolist(), strict=True)),
    }


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_run(output, fitted, metrics, predictions, manifest):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-", dir=output.parent) as temp:
        staging = Path(temp)
        joblib.dump(fitted, staging / "pipeline.joblib")
        write_json(staging / "metrics.json", metrics)
        with (staging / "holdout_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["row_index", "outcome", "predicted_outcome", "model_score"])
            writer.writerows(predictions)
        render_figures(staging)
        manifest["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(staging.iterdir())}
        write_json(staging / "manifest.json", manifest)
        # Publish only a complete run. Finished output directories are nonempty.
        if os.path.lexists(output):
            raise FileExistsError(f"Output directory already exists: {output}")
        staging.rename(output)


def run_benchmark(data_path, output):
    """Run one benchmark with a fresh output directory and return its metrics."""
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(f"Output directory already exists: {output}")
    features, outcome, data_hash = load_dataset(data_path)
    development, holdout = train_test_split(
        features.index.to_numpy(), test_size=HOLDOUT_FRACTION, random_state=SEED, stratify=outcome,
    )
    x_dev, y_dev = features.loc[development], outcome.loc[development]
    x_holdout, y_holdout = features.loc[holdout], outcome.loc[holdout]
    if y_holdout.nunique() != 2:
        raise ValueError("Holdout must include both Outcome labels")
    with threadpool_limits(limits=1):
        selected, fitted, cv, validation_rows = select_model(x_dev, y_dev)
        evaluation, predictions = evaluate_holdout(fitted, x_holdout, y_holdout)
        metrics = {
            "selected_model": selected,
            "cv": cv,
            "holdout": evaluation,
            "data": {
                "all": data_summary(features, outcome, fitted),
                "development": data_summary(x_dev, y_dev, fitted),
                "holdout": data_summary(x_holdout, y_holdout, fitted),
            },
            "development_imputation_medians": dict(zip(
                FEATURES, fitted["imputer"].statistics_.tolist(), strict=True,
            )),
        }
    source_dir = Path(__file__).resolve().parent
    manifest = {
        "format_version": 1,
        "dataset_sha256": data_hash,
        "predictors": FEATURES,
        "zero_as_missing": ZERO_AS_MISSING,
        "seed": SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "fold_count": FOLD_COUNT,
        "selection_metrics": SELECTION_METRICS,
        "row_index_convention": "Zero-based data row, excluding the CSV header",
        "development_rows": development.tolist(),
        "holdout_rows": holdout.tolist(),
        "cv_validation_rows": validation_rows,
        "python": platform.python_version(),
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "dependencies": {name: version(name) for name in (
            "joblib", "matplotlib", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl",
        )},
        "code_sha256": {name: file_hash(source_dir / name) for name in BENCHMARK_FILES},
        "python_pin_sha256": file_hash(source_dir.parent / ".python-version"),
        "requirements_sha256": file_hash(source_dir.parent / "requirements.txt"),
    }
    write_run(output, fitted, metrics, predictions, manifest)
    return metrics


def print_summary(metrics):
    print("Development cross-validation (mean ± population SD)")
    for name, scores in metrics["cv"].items():
        formatted = ", ".join(f"{metric} {summary['mean']:.4f} ± {summary['std']:.4f}"
                              for metric, summary in scores.items())
        print(f"  {name}: {formatted}")
    holdout = metrics["holdout"]
    print(f"Selected model: {metrics['selected_model']}")
    for metric in ("macro_f1", "roc_auc", "average_precision"):
        print(f"Holdout {metric}: {holdout[metric]:.4f}")
    print(f"Holdout confusion matrix: {holdout['confusion_matrix']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Local CSV path")
    parser.add_argument("--output", "--save-dir", type=Path, default=Path("reports/benchmark"),
                        help="New directory for the fitted pipeline and benchmark outputs")
    args = parser.parse_args()
    try:
        results = run_benchmark(args.data, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print_summary(results)
    print(f"Saved benchmark to {args.output}")


if __name__ == "__main__":
    main()
