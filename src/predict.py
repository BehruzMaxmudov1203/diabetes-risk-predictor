"""Predict the historical Outcome label for a raw example."""

import argparse
import json
from numbers import Real
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import FEATURES, require_columns, validate_features
from src.models import model_scores


ARGUMENTS = (
    ("pregnancies", "Pregnancies"),
    ("glucose", "Glucose"),
    ("bp", "BloodPressure"),
    ("skin", "SkinThickness"),
    ("insulin", "Insulin"),
    ("bmi", "BMI"),
    ("dpf", "DiabetesPedigreeFunction"),
    ("age", "Age"),
)


def predict_outcome(pipeline, measurements):
    """Validate one raw row, then use the fitted pipeline for label and score."""
    require_columns(measurements, FEATURES)
    for name, value in measurements.items():
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number or an explicit null")
        try:
            finite = np.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{name} must be a finite number")
    features = validate_features(pd.DataFrame([measurements], columns=FEATURES))
    with threadpool_limits(limits=1):
        predicted = pipeline.predict(features)
        scores, score_kind = model_scores(pipeline, features)
    return {
        "predicted_outcome": int(predicted[0]),
        "model_score": float(scores[0]),
        "score_kind": score_kind,
    }


def parse_measurement(value):
    if value.lower() == "missing":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("enter a number or 'missing'") from exc


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Educational benchmark only. No clinical use.",
    )
    parser.add_argument("--model", type=Path, default=Path("reports/run-1/pipeline.joblib"),
                        help="Path to a trusted fitted pipeline")
    for option, feature in ARGUMENTS:
        parser.add_argument(f"--{option}", type=parse_measurement, required=True, help=feature)
    args = parser.parse_args()

    try:
        model = joblib.load(args.model)
        result = predict_outcome(model, {feature: getattr(args, option) for option, feature in ARGUMENTS})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
