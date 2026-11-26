"""Run development-only analyses and describe the frozen Stage 1 holdout."""

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import DEFAULT_DATA, FEATURES, ZERO_AS_MISSING, load_dataset
from src.predict import predict_outcome
from src.stage2_development import (
    CALIBRATION_SEED, INNER_FOLDS, PERMUTATION_REPEATS, PERMUTATION_SEED, development_analysis,
)
from src.stage2_reports import write_reports
from src.stage2_statistics import (
    AGE_GROUPS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, THRESHOLDS, development_thresholds,
    paired_bootstrap, subgroup_statistics,
)
from src.train import file_hash, write_json


ROOT = Path(__file__).resolve().parents[1]
STAGE1_MANIFEST = "dc8fdf059b151d1ac51fbb32ee5d247a57754098fb64f780d70ce2318d53f220"
ORIGINAL_BACKUP = "c3c95a01d31df48452e9da74c035e7a79a8cca50645611160e1bec58b762607d"
HOLDOUT_LIMITATION = (
    "The Stage 1 holdout may overlap records previously inspected during legacy model selection. "
    "Its frozen predictions provide historical benchmark evidence. External validation has not been performed."
)


def verify_stage1(root):
    for name, expected in (
        ("reports/run-1/manifest.json", STAGE1_MANIFEST),
        ("reports/run-2/manifest.json", STAGE1_MANIFEST),
    ):
        if file_hash(root / name) != expected:
            raise ValueError(f"Frozen Stage 1 input hash mismatch: {name}")

    # Public checkouts include the frozen benchmark. The original archive is local.
    backup = root / "backups" / "stage1-original.tar.gz"
    if os.path.lexists(backup) and file_hash(backup) != ORIGINAL_BACKUP:
        raise ValueError("Original backup hash mismatch: backups/stage1-original.tar.gz")

    runs = [root / "reports" / name for name in ("run-1", "run-2")]
    manifest = json.loads((runs[0] / "manifest.json").read_text(encoding="utf-8"))
    for run in runs:
        for name, expected in manifest["artifacts_sha256"].items():
            if file_hash(run / name) != expected:
                raise ValueError(f"Frozen Stage 1 artifact hash mismatch: {run.name}/{name}")
    expected_hashes = {
        **{f"src/{name}": digest for name, digest in manifest["code_sha256"].items()},
        "requirements.txt": manifest["requirements_sha256"],
        ".python-version": manifest["python_pin_sha256"],
    }
    for name, expected in expected_hashes.items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Frozen Stage 1 dependency hash mismatch: {name}")
    return manifest


def load_frozen_predictions(path, manifest, outcome):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    frozen = pd.DataFrame({
        "outcome": [int(row["outcome"]) for row in rows],
        "predicted_outcome": [int(row["predicted_outcome"]) for row in rows],
        "model_score": [float(row["model_score"]) for row in rows],
    }, index=pd.Index([int(row["row_index"]) for row in rows], name="row_index"))
    if frozen.index.tolist() != manifest["holdout_rows"] or not frozen.index.is_unique:
        raise ValueError("Frozen holdout prediction row indices disagree with the Stage 1 manifest")
    if not np.array_equal(outcome.loc[frozen.index], frozen["outcome"]):
        raise ValueError("Frozen holdout outcomes disagree with the dataset at the recorded row indices")
    return frozen


def robustness_checks(frozen_model):
    """Exercise the unchanged Stage 1 API with a synthetic input and verified pipeline."""
    raw = dict(zip(FEATURES, [0, 175, 78, 25, 120, 34.2, 0.58, 46], strict=True))
    normal = predict_outcome(frozen_model, raw)
    frame = pd.DataFrame([raw], columns=FEATURES, dtype=float)
    expected = (int(frozen_model.predict(frame)[0]), float(frozen_model.decision_function(frame)[0]))
    if normal["predicted_outcome"] != expected[0] or not np.isclose(normal["model_score"], expected[1], rtol=0, atol=1e-12):
        raise RuntimeError("Stage 1 API and exact frozen pipeline disagree on the valid input")
    if tuple(frozen_model["imputer"].feature_names_in_) != FEATURES:
        raise RuntimeError("Canonical feature order differs from the frozen imputer schema")
    reversed_order = predict_outcome(frozen_model, dict(reversed(list(raw.items()))))
    if normal != reversed_order:
        raise RuntimeError("Changing dictionary key order unexpectedly changed the prediction")

    missing = predict_outcome(frozen_model, {**raw, **dict.fromkeys(ZERO_AS_MISSING)})
    sentinels = predict_outcome(frozen_model, {**raw, **dict.fromkeys(ZERO_AS_MISSING, 0)})
    if missing != sentinels:
        raise RuntimeError("Explicit missing values and Stage 1 zero sentinels disagree")
    invalid = (
        ("Omitted required feature", {name: value for name, value in raw.items() if name != "Age"}, "exactly"),
        ("Null for a required field", {**raw, "Age": None}, "Age is required"),
        ("Negative value", {**raw, "Pregnancies": -1}, "Pregnancies"),
        ("Above a project guardrail", {**raw, "BMI": 101}, "BMI"),
        ("Unexpected feature", {**raw, "Other": 1}, "exactly"),
        ("Wrong data type", {**raw, "Glucose": "175"}, "Glucose"),
        ("Boolean input", {**raw, "Age": False}, "Age"),
        ("Noninteger input", {**raw, "Pregnancies": 0.5}, "whole number"),
        ("NaN input", {**raw, "Glucose": np.nan}, "Glucose must be a finite number"),
        ("Infinite input", {**raw, "Insulin": np.inf}, "Insulin must be a finite number"),
    )
    rejections = {}
    for case, values, message in invalid:
        try:
            predict_outcome(frozen_model, values)
        except ValueError as exc:
            if message not in str(exc):
                raise
            rejections[case] = str(exc)
        else:
            raise RuntimeError(f"Unexpected acceptance of invalid input: {case}")
    return {"canonical_order": FEATURES, "zero_pregnancies": normal,
            "explicit_missing": missing, "reversed_keys_match": True, "rejections": rejections}


def run_analysis(output):
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(f"Output directory already exists: {output}")
    manifest = verify_stage1(ROOT)
    features, outcome, digest = load_dataset(DEFAULT_DATA)
    if digest != manifest["dataset_sha256"]:
        raise ValueError("Local dataset differs from Stage 1")
    development, holdout = manifest["development_rows"], manifest["holdout_rows"]
    if sorted(development + holdout) != features.index.tolist():
        raise ValueError("Stage 1 split must partition the local data")

    run = ROOT / "reports" / "run-1"
    fitted = joblib.load(run / "pipeline.joblib")
    with threadpool_limits(limits=1):
        oof, calibration, feature = development_analysis(
            fitted, features.loc[development], outcome.loc[development], manifest["cv_validation_rows"],
        )
        thresholds = development_thresholds(oof["outcome"], oof["model_score"])
        robustness = robustness_checks(fitted)

    frozen = load_frozen_predictions(run / "holdout_predictions.csv", manifest, outcome)
    intervals = paired_bootstrap(frozen["outcome"], frozen["predicted_outcome"], frozen["model_score"])
    groups = subgroup_statistics(features, outcome, development, frozen)
    results = {
        "holdout_limitation": HOLDOUT_LIMITATION,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "n": len(frozen), "metrics": intervals},
        "thresholds": thresholds, "calibration": calibration,
        "features": feature, "subgroups": groups, "robustness": robustness,
    }
    stage1_metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["holdout"]
    expected = [stage1_metrics[name] for name in ("macro_f1", "roc_auc", "average_precision")]
    actual = [intervals[name]["estimate"] for name in ("macro_f1", "roc_auc", "average_precision")]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage2-", dir=output.parent) as directory:
        temp = Path(directory)
        oof.to_csv(temp / "development_oof.csv", lineterminator="\n")
        write_json(temp / "analysis.json", results)
        write_reports(temp, results)
        write_json(temp / "manifest.json", {
            "dataset_sha256": digest, "stage1_manifest_sha256": STAGE1_MANIFEST,
            "stage1_files_sha256": manifest["artifacts_sha256"],
            "original_backup_sha256": ORIGINAL_BACKUP,
            "code_sha256": {path.name: file_hash(path) for path in sorted((ROOT / "src").glob("stage2*.py"))},
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "dependencies": {name: version(name) for name in manifest["dependencies"]},
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "subgroup_bootstrap_seeds": [group["seed"] for group in groups], "subgroups": AGE_GROUPS,
            "comparison_thresholds": THRESHOLDS, "calibration_inner_fold_count": INNER_FOLDS,
            "calibration_inner_fold_seed_base": CALIBRATION_SEED,
            "permutation_seed_base": PERMUTATION_SEED, "permutation_repeats": PERMUTATION_REPEATS,
            "artifacts_sha256": {path.name: file_hash(path) for path in sorted(temp.iterdir())},
        })
        if os.path.lexists(output):
            raise FileExistsError(f"Output directory already exists: {output}")
        temp.rename(output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A fresh directory for Stage 2 outputs")
    args = parser.parse_args()
    try:
        results = run_analysis(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Verified both frozen Stage 1 runs.")
    print(f"Bootstrap: {results['bootstrap']['draws']:,} draws of {results['bootstrap']['n']} frozen rows.")
    print(f"Development: {results['thresholds']['n']} out-of-fold predictions. Thresholds compared: {THRESHOLDS}.")
    print("Compared native Logistic Regression and nested sigmoid calibration on development data.")
    print(f"Saved Stage 2 analysis to {args.output}")


if __name__ == "__main__":
    main()
