"""Statistics for fixed predictions and development decision margins."""

import numpy as np
from sklearn.metrics import precision_recall_curve


BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 10_000
THRESHOLDS = (-0.5, 0.0, 0.5)
AGE_GROUPS = ((21, 29, "21–29"), (30, 49, "30–49"), (50, None, "50+"))
METRICS = (
    "macro_f1", "roc_auc", "average_precision",
    "positive_precision", "positive_recall", "negative_precision", "negative_recall",
)


def divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0,
    )


def prediction_metrics(tn, fp, fn, tp):
    positive_f1 = divide(2 * tp, 2 * tp + fp + fn)
    negative_f1 = divide(2 * tn, 2 * tn + fp + fn)
    return {
        "macro_f1": (np.nan_to_num(positive_f1) + np.nan_to_num(negative_f1)) / 2,
        "positive_precision": divide(tp, tp + fp),
        "positive_recall": divide(tp, tp + fn),
        "negative_precision": divide(tn, tn + fn),
        "negative_recall": divide(tn, tn + fp),
    }


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def paired_statistics(outcome, predicted, margin, rows):
    """Score each row-index sample, combining tied margins before ROC/AP integration."""
    actual, predicted = outcome[rows], predicted[rows]
    tp = ((actual == 1) & (predicted == 1)).sum(axis=1)
    tn = ((actual == 0) & (predicted == 0)).sum(axis=1)
    positives = (actual == 1).sum(axis=1)
    negatives = rows.shape[1] - positives
    result = prediction_metrics(tn, negatives - tn, positives - tp, tp)

    # Sorting each draw also handles duplicate sampled rows. Evaluate each score
    # once, at the last position of its tie group.
    scores = margin[rows]
    order = np.argsort(-scores, axis=1, kind="stable")
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    positive = np.take_along_axis(actual, order, axis=1)
    ends = np.column_stack((sorted_scores[:, :-1] != sorted_scores[:, 1:], np.ones(len(rows), bool)))
    tps = np.cumsum(positive, axis=1)
    fps = np.cumsum(1 - positive, axis=1)
    positions = np.arange(1, rows.shape[1] + 1)
    last = np.maximum.accumulate(np.where(ends, positions, 0), axis=1)[:, :-1]
    previous_tps = np.take_along_axis(np.column_stack((np.zeros(len(rows), int), tps)),
                                      np.column_stack((np.zeros(len(rows), int), last)), axis=1)
    previous_fps = np.take_along_axis(np.column_stack((np.zeros(len(rows), int), fps)),
                                      np.column_stack((np.zeros(len(rows), int), last)), axis=1)
    roc_area = np.where(ends, (fps - previous_fps) * (tps + previous_tps), 0).sum(axis=1)
    ap_area = np.where(ends, (tps - previous_tps) * (tps / positions), 0).sum(axis=1)
    result["roc_auc"] = divide(roc_area, 2 * positives * negatives)
    result["average_precision"] = divide(ap_area, np.where(negatives > 0, positives, 0))
    return result


def paired_bootstrap(outcome, predicted, margin, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Compute percentile intervals by jointly resampling labels, predictions and scores."""
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    outcome, predicted, margin = (np.asarray(values) for values in (outcome, predicted, margin))
    n = len(outcome)
    if any(values.shape != (n,) for values in (outcome, predicted, margin)):
        raise ValueError("Bootstrap inputs must be aligned one-dimensional arrays")
    if not np.isin(outcome, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Bootstrap requires binary outcome and prediction values")
    if not np.isfinite(margin).all():
        raise ValueError("Bootstrap requires finite model scores")
    if n == 0:
        return {name: {"estimate": None, "low": None, "high": None, "valid": 0} for name in METRICS}

    point = paired_statistics(outcome, predicted, margin, np.arange(n)[None, :])
    samples = {name: [] for name in METRICS}
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 1000):
        rows = rng.integers(n, size=(min(1000, draws - start), n))
        values = paired_statistics(outcome, predicted, margin, rows)
        for name in METRICS:
            samples[name].append(values[name])
    result = {}
    for name in METRICS:
        distribution = np.concatenate(samples[name])
        valid = distribution[np.isfinite(distribution)]
        low, high = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else (None, None)
        result[name] = {"estimate": finite_or_none(point[name][0]), "low": low, "high": high,
                        "valid": len(valid)}
    return result


def threshold_metrics(outcome, margin, threshold):
    predicted = margin > threshold
    positives = outcome == 1
    tp = int((predicted & positives).sum())
    tn = int((~predicted & ~positives).sum())
    fp = int(predicted.sum()) - tp
    fn = int(positives.sum()) - tp
    result = {key: finite_or_none(value) for key, value in prediction_metrics(tn, fp, fn, tp).items()}
    result.update(
        threshold=float(threshold), positive_f1=finite_or_none(divide(2 * tp, 2 * tp + fp + fn)),
        confusion_matrix=[[tn, fp], [fn, tp]],
    )
    return result


def development_thresholds(outcome, margin):
    """Contrast three predefined margins without selecting an operating threshold."""
    outcome, margin = np.asarray(outcome), np.asarray(margin)
    values = np.unique(margin)
    precision, recall, _ = precision_recall_curve(outcome, margin)
    return {
        "n": len(outcome),
        "selected_threshold": None,
        "comparison": [threshold_metrics(outcome, margin, value) for value in THRESHOLDS],
        "curve": [threshold_metrics(outcome, margin, value)
                  for value in np.r_[np.nextafter(values[0], -np.inf), values]],
        "precision_recall": {"precision": precision.tolist(), "recall": recall.tolist()},
    }


def subgroup_statistics(features, outcome, development_rows, frozen):
    """Join the existing prediction rows to ages by their validated dataset index."""
    holdout_ages = features.loc[frozen.index, "Age"]
    groups = []
    for i, (low, high, label) in enumerate(AGE_GROUPS, start=1):
        def in_group(ages):
            return ages.ge(low) if high is None else ages.between(low, high)

        cohort = outcome[in_group(features["Age"])]
        development = cohort.loc[cohort.index.intersection(development_rows)]
        predictions = frozen.loc[in_group(holdout_ages)]
        counts = {
            name: {"n": len(labels), "class_0": int((labels == 0).sum()),
                   "class_1": int((labels == 1).sum())}
            for name, labels in (("all", cohort), ("development", development),
                                 ("holdout", predictions["outcome"]))
        }
        seed = BOOTSTRAP_SEED + i
        metrics = paired_bootstrap(
            predictions["outcome"], predictions["predicted_outcome"], predictions["model_score"], seed=seed,
        )
        holdout = counts["holdout"]
        groups.append({
            "age_group": label,
            "counts": counts,
            "small": holdout["n"] < 30 or min(holdout["class_0"], holdout["class_1"]) < 10,
            "seed": seed,
            "metrics": {name: metrics[name] for name in ("macro_f1", "roc_auc", "positive_recall")},
        })
    return groups
