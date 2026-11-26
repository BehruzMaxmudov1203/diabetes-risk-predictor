"""Development-only out-of-fold analysis of the Stage 1 logistic pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import FEATURES, zero_to_missing


INNER_FOLDS = 4
CALIBRATION_SEED = 420
PERMUTATION_SEED = 4200
PERMUTATION_REPEATS = 20
CORRELATED_PAIRS = (("Pregnancies", "Age"), ("BMI", "SkinThickness"), ("Glucose", "Insulin"))
RELIABILITY_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def calibration_comparison(oof):
    estimates = {}
    for column in ("native_probability", "sigmoid_probability"):
        probability = oof[column].to_numpy()
        target = oof["outcome"].to_numpy()
        by_fold = [
            {"fold": int(fold), "brier": brier_score_loss(rows["outcome"], rows[column]),
             "log_loss": log_loss(rows["outcome"], rows[column], labels=[0, 1])}
            for fold, rows in oof.groupby("fold", sort=True)
        ]
        bin_index = np.digitize(probability, RELIABILITY_EDGES[1:-1])
        bins = []
        for i, (low, high) in enumerate(zip(RELIABILITY_EDGES[:-1], RELIABILITY_EDGES[1:], strict=True)):
            inside = bin_index == i
            bins.append({
                "low": float(low), "high": float(high), "count": int(inside.sum()),
                "mean_output": float(probability[inside].mean()) if inside.any() else None,
                "observed_fraction": float(target[inside].mean()) if inside.any() else None,
            })
        estimates[column] = {
            "brier": brier_score_loss(target, probability),
            "log_loss": log_loss(target, probability, labels=[0, 1]),
            "roc_auc": roc_auc_score(target, probability),
            "average_precision": average_precision_score(target, probability),
            "by_fold": by_fold, "bins": bins,
        }
    return estimates


def validation_permutations(fitted, x_validation, y_validation, fold):
    """Shuffle validation inputs only, using the same row shuffles for paired comparisons."""
    rng = np.random.default_rng(PERMUTATION_SEED + fold)
    permutations = [rng.permutation(len(x_validation)) for _ in range(PERMUTATION_REPEATS)]
    baseline = roc_auc_score(y_validation, fitted.decision_function(x_validation))
    changes = {}
    for columns in [(name,) for name in FEATURES] + list(CORRELATED_PAIRS):
        permuted = x_validation.copy()
        values = x_validation.loc[:, list(columns)].to_numpy()
        losses = []
        for order in permutations:
            permuted.loc[:, list(columns)] = values[order]
            loss = baseline - roc_auc_score(y_validation, fitted.decision_function(permuted))
            losses.append(loss)
        changes[" + ".join(columns)] = float(np.mean(losses))
    return changes


def feature_summary(fitted, features, coefficient_folds, importance_folds):
    missing = zero_to_missing(features)
    pairs = []
    for left, right in CORRELATED_PAIRS:
        observed = missing.loc[:, [left, right]].dropna()
        pairs.append({
            "left": left, "right": right, "n": len(observed),
            "spearman": float(observed[left].corr(observed[right], method="spearman")),
        })
    coefficients = {}
    for i, name in enumerate(FEATURES):
        fold_values = coefficient_folds[:, i]
        coefficients[name] = {
            "standardized_coefficient": float(fitted["classifier"].coef_[0, i]),
            "development_scale": float(fitted["scaler"].scale_[i]),
            "development_missing": int(missing[name].isna().sum()),
            "fold_coefficients": fold_values.tolist(),
            "fold_mean": float(fold_values.mean()),
            "fold_sd": float(fold_values.std()),
        }

    importance = {}
    for name in importance_folds[0]:
        folds = np.array([fold[name] for fold in importance_folds])
        importance[name] = {"folds": folds.tolist(), "mean": float(folds.mean()), "sd": float(folds.std())}
    return {"coefficients": coefficients, "permutation_importance": importance, "correlation_pairs": pairs}


def development_analysis(frozen_model, features, outcome, validation_folds):
    """Clone the Stage 1 estimator for every fit and predict untouched outer-fold rows."""
    fold_rows = [row for fold in validation_folds for row in fold]
    if sorted(fold_rows) != sorted(features.index) or not features.index.equals(outcome.index):
        raise ValueError("Validation folds must partition the aligned development rows")

    records, coefficient_folds, importance_folds = [], [], []
    for fold, validation in enumerate(validation_folds, start=1):
        training = features.index[~features.index.isin(validation)]
        x_train, y_train = features.loc[training], outcome.loc[training]
        x_validation, y_validation = features.loc[validation], outcome.loc[validation]
        model = clone(frozen_model).fit(x_train, y_train)
        inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=CALIBRATION_SEED + fold)
        calibration = CalibratedClassifierCV(
            clone(frozen_model), method="sigmoid", cv=inner_cv, ensemble=False, n_jobs=1,
        ).fit(x_train, y_train)
        records.append(pd.DataFrame({
            "fold": fold,
            "outcome": y_validation,
            "model_score": model.decision_function(x_validation),
            "native_probability": model.predict_proba(x_validation)[:, 1],
            "sigmoid_probability": calibration.predict_proba(x_validation)[:, 1],
        }, index=x_validation.index))
        coefficient_folds.append(model["classifier"].coef_[0])
        importance_folds.append(validation_permutations(model, x_validation, y_validation, fold))

    oof = pd.concat(records).sort_index().rename_axis("row_index")
    features_report = feature_summary(frozen_model, features, np.asarray(coefficient_folds), importance_folds)
    return oof, calibration_comparison(oof), features_report
