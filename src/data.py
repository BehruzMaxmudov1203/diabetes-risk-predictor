"""Schema and deterministic missing-value conventions for the experiment."""

import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd


# Inclusive input guardrails for this experiment, independent of sample extrema.
# Zero is also accepted as a missing sentinel for the five measurements below.
FEATURE_BOUNDS = {
    "Pregnancies": (0, 30),
    "Glucose": (1, 500),
    "BloodPressure": (1, 200),
    "SkinThickness": (1, 150),
    "Insulin": (1, 1500),
    "BMI": (1, 100),
    "DiabetesPedigreeFunction": (0, 5),
    "Age": (21, 120),
}
FEATURES = tuple(FEATURE_BOUNDS)
INTEGER_FEATURES = ("Pregnancies", "Age")
ZERO_AS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
TARGET = "Outcome"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"


def require_columns(columns, expected):
    if len(columns) != len(expected) or set(columns) != set(expected):
        raise ValueError(f"Expected exactly these fields: {', '.join(expected)}")


def validate_features(frame):
    """Return predictors in canonical order; preserve raw zeros and explicit nulls."""
    require_columns(frame.columns, FEATURES)
    numeric = pd.DataFrame(index=frame.index)
    for name, (low, high) in FEATURE_BOUNDS.items():
        raw = frame[name]
        try:
            if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
                raise ValueError("boolean")
            values = pd.to_numeric(raw, errors="raise")
            if np.iscomplexobj(values):
                raise ValueError("complex number")
            values = values.astype(float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be numeric") from exc

        present = values.dropna()
        if not np.isfinite(present).all():
            raise ValueError(f"{name} must be finite")
        if name in ZERO_AS_MISSING:
            present = present[present != 0]
        elif values.isna().any():
            raise ValueError(f"{name} is required and must be provided")
        if not present.between(low, high).all():
            raise ValueError(f"{name} must be between {low} and {high}")
        if name in INTEGER_FEATURES and not (present % 1 == 0).all():
            raise ValueError(f"{name} must be a whole number")
        numeric[name] = values
    return numeric


def validate_dataset(frame):
    require_columns(frame.columns, (*FEATURES, TARGET))
    raw_target = frame[TARGET]
    try:
        if raw_target.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError("boolean")
        target = pd.to_numeric(raw_target, errors="raise")
        if np.iscomplexobj(target):
            raise ValueError("complex number")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Outcome must contain only the numeric labels 0 and 1") from exc
    if not target.isin([0, 1]).all() or set(target) != {0, 1}:
        raise ValueError("Outcome must contain both labels 0 and 1, with no missing values")
    return validate_features(frame.loc[:, list(FEATURES)]), target.astype(int)


def load_dataset(path):
    """Validate a local CSV and hash the exact bytes used for loading."""
    content = Path(path).read_bytes()
    reader = csv.reader(StringIO(content.decode("utf-8-sig")), strict=True)
    columns = next(reader, [])
    require_columns(columns, (*FEATURES, TARGET))
    records = []
    for row in reader:
        if len(row) != len(columns):
            raise ValueError(f"Unexpected number of CSV fields at line {reader.line_num}")
        records.append([value if value.strip() else None for value in row])
    features, target = validate_dataset(pd.DataFrame(records, columns=columns))
    return features, target, sha256(content).hexdigest()


def zero_to_missing(features):
    """Map measurement sentinels to NaN without learning from any row."""
    require_columns(features.columns, FEATURES)
    return features.mask(features.eq(0) & features.columns.isin(ZERO_AS_MISSING))
