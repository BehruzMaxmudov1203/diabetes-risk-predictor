"""Render reproducible Stage 2 tables and plots from computed analysis results."""

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


METRIC_LABELS = {
    "macro_f1": "Macro F1", "roc_auc": "ROC-AUC", "average_precision": "Average precision",
    "positive_precision": "Outcome 1 precision", "positive_recall": "Outcome 1 recall",
    "negative_precision": "Outcome 0 precision", "negative_recall": "Outcome 0 recall",
}


def number(value):
    return "N/A" if value is None else f"{value:.4f}"


def interval(result):
    return f"[{number(result['low'])}, {number(result['high'])}]" if result["valid"] else "N/A"


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in rows)])


def statistical_report(results):
    bootstrap = results["bootstrap"]
    holdout_table = table(
        ("Metric", "Frozen estimate", "95% percentile interval", "Valid draws"),
        [(METRIC_LABELS[key], number(result["estimate"]), interval(result), f"{result['valid']:,}")
         for key, result in bootstrap["metrics"].items()],
    )
    calibrations = results["calibration"]
    native, sigmoid = (calibrations[name] for name in ("native_probability", "sigmoid_probability"))
    names = {"native_probability": "Native logistic output", "sigmoid_probability": "Nested sigmoid"}
    calibration_table = table(
        ("Development OOF mapping", "Brier score", "Log loss", "ROC-AUC", "Average precision"),
        [(names[key], *(number(value[metric]) for metric in ("brier", "log_loss", "roc_auc", "average_precision")))
         for key, value in calibrations.items()],
    )
    bins_table = table(
        ("Mapping", "Bin", "Count", "Mean output", "Observed Outcome 1 fraction"),
        [(names[key], f"{b['low']:.1f}–{b['high']:.1f}", b["count"], number(b["mean_output"]),
          number(b["observed_fraction"])) for key, value in calibrations.items() for b in value["bins"]],
    )
    fold_table = table(
        ("Outer fold", "Native Brier", "Sigmoid Brier", "Native log loss", "Sigmoid log loss"),
        [(native["fold"], number(native["brier"]), number(calibrated["brier"]),
          number(native["log_loss"]), number(calibrated["log_loss"]))
         for native, calibrated in zip(calibrations["native_probability"]["by_fold"],
                                       calibrations["sigmoid_probability"]["by_fold"], strict=True)],
    )
    return f"""# Statistical evaluation

{results['holdout_limitation']}

## Paired bootstrap of frozen holdout predictions

Each of {bootstrap['draws']:,} bootstrap draws independently sampled {bootstrap['n']} rows with replacement using NumPy's default RNG with seed {bootstrap['seed']}. Each sampled row carries its recorded label, frozen predicted label, and frozen decision margin together. Bounds are the 2.5th and 97.5th percentiles of the valid metric draws. ROC-AUC and average precision exclude single-class draws by design. Precision and recall exclude draws with zero denominators. Macro F1 uses both class labels and a zero contribution for an undefined class F1.

{holdout_table}

These intervals reflect row-resampling variation conditional on the frozen predictions and assume exchangeable rows. They do not account for model-fitting and selection variation, possible repeated participants, earlier holdout inspection, or shifts to other cohorts. The sample has 154 rows and 54 Outcome 1 records. Several intervals are wide, and 10,000 Monte Carlo draws cannot add observations or resolve the prior-inspection limitation.

## Development-only calibration experiment

Both mappings were evaluated on the same five development outer validation folds. The native output is Logistic Regression's usual logistic transformation for class 1. Sigmoid calibration used four shuffled stratified inner folds on each outer training split. The sigmoid was fitted to inner out-of-fold scores, and the base estimator was refitted within that outer training split. Outer validation observations served only to score the two mappings. These outer folds were also used in Stage 1 model selection, so the calibration comparison is exploratory.

{calibration_table}

{fold_table}

{bins_table}

The [reliability diagram](calibration_reliability.png) uses five equal-width bins over [0, 1]. The right edge belongs to the next bin, with 1 included in the last bin. Brier score and log loss summarize probability forecast quality, with lower values preferred. They depend on both calibration and discrimination. ROC-AUC and average precision summarize ranking and do not establish calibration. [Scikit-learn probability calibration guide](https://scikit-learn.org/stable/modules/calibration)

The nested sigmoid changed pooled Brier score by {sigmoid['brier'] - native['brier']:+.4f} and pooled log loss by {sigmoid['log_loss'] - native['log_loss']:+.4f}. The comparison does not establish reliable calibration. The results are close, the smaller bins carry sampling uncertainty, and there is no fresh validation cohort. The probability mappings are analysis-only outputs for the historical dataset label. Inference continues to emit the signed decision margin, which is not a probability.
"""


def threshold_report(results):
    thresholds = results["thresholds"]
    comparison = table(
        ("Threshold", "Precision (Outcome 1)", "Recall (Outcome 1)", "Specificity",
         "F1 (Outcome 1)", "Macro F1", "Confusion matrix"),
        [(f"{item['threshold']:+.1f}", *(number(item[name]) for name in
          ("positive_precision", "positive_recall", "negative_recall", "positive_f1", "macro_f1")),
          f"`{item['confusion_matrix']}`") for item in thresholds["comparison"]],
    )
    return f"""# Decision threshold analysis

{results['holdout_limitation']}

The analysis used {thresholds['n']} out-of-fold development margins. Each row was scored by a fresh clone of the Stage 1 Logistic Regression pipeline fitted on the other four development folds. The comparison thresholds were fixed before analysis at −0.5, 0, and +0.5 on the signed decision-margin scale. A row is predicted as Outcome 1 when its margin exceeds the threshold. A margin equal to the threshold maps to Outcome 0, matching the default binary Logistic Regression rule at 0.

{comparison}

Specificity is Outcome 0 recall. Confusion matrices use recorded labels for rows and predicted labels for columns in order 0, 1. Metrics here pool all out-of-fold predictions. Stage 1 model selection used the mean of five fold scores. The [development curves](development_thresholds.png) show the precision–recall trade-off and performance across all resulting decision rules. The standard precision–recall curve enumerates thresholds with the inclusive comparison used by scikit-learn. The margin-performance panel uses the strict comparison in the table.

The comparison illustrates trade-offs and supplies no threshold-selection rule. No alternative threshold was adopted or evaluated on the Stage 1 holdout. An operating threshold would require a defined use and defensible error costs. Neither is established for this educational dataset, and the margin is not a probability.
"""


def feature_report(results):
    features = results["features"]
    importance_by_feature = features["permutation_importance"]
    leading = sorted(features["coefficients"], key=lambda feature: importance_by_feature[feature]["mean"],
                     reverse=True)[:2]
    first, second = (f"{name} ({number(importance_by_feature[name]['mean'])})" for name in leading)
    coefficients = table(
        ("Feature", "Frozen coefficient", "Development scale", "Development missing",
         "Fold coefficient mean ± SD"),
        [(name, number(c["standardized_coefficient"]), number(c["development_scale"]),
          c["development_missing"], f"{number(c['fold_mean'])} ± {number(c['fold_sd'])}")
         for name, c in features["coefficients"].items()],
    )
    importance = table(
        ("Permuted feature or pair", "Fold ROC-AUC drops", "Mean drop ± fold SD"),
        [(name, ", ".join(map(number, p["folds"])), f"{number(p['mean'])} ± {number(p['sd'])}")
         for name, p in features["permutation_importance"].items()],
    )
    correlations = table(
        ("Predefined pair", "Development rows with both observed", "Spearman correlation"),
        [(f"{p['left']} + {p['right']}", p["n"], number(p["spearman"])) for p in features["correlation_pairs"]],
    )
    return f"""# Feature analysis

{results['holdout_limitation']} Feature analysis used development data and the coefficients of the frozen development-fit pipeline.

## Logistic Regression coefficients

Each fitted training pipeline recoded five zero sentinels, applied median imputation, and standardized the resulting features before fitting the classifier. A coefficient describes how the model margin changes with one fitted training SD of the imputed feature, holding the other transformed inputs fixed. Fold coefficients use the corresponding fold's own scale. Fold SD describes observed variation across five fitted models. Coefficients are model associations and do not establish causal effects or changes in medical risk.

{coefficients}

## Validation-fold permutation importance

Each fold used its fitted pipeline to measure ROC-AUC on its untouched development validation rows. Each raw feature was shuffled 20 times within those rows, and the drop in ROC-AUC was measured against the unshuffled predictions. The same permutations were used for comparisons within each fold. Three predefined pairs were shuffled jointly using a common row order within each pair, preserving the pair's internal relationship. The table equally weights fold-level mean drops. The SD is population SD across folds and is not a confidence interval. [Scikit-learn guide to permutation importance](https://scikit-learn.org/stable/modules/permutation_importance)

{importance}

The largest mean single-feature drops were for {first} and {second}. Near-zero or negative drops describe the measured response to shuffling in this pipeline and these validation folds.

## Sensitivity to correlated predictors

{correlations}

Spearman correlations use jointly observed development values after sentinel conversion, before imputation. Comparing single and joint shuffles illustrates how related features can share predictive information or affect the model together. Joint drops are not additive and marginal shuffles can create unusual feature combinations. Shuffling a raw feature also shuffles its missingness pattern. Median imputation compresses variation, especially for insulin and skin thickness. The results depend on the fitted model, the preprocessing, and the available measurements. No feature was selected or removed.
"""


def subgroup_report(results):
    groups = results["subgroups"]
    counts = table(
        ("Age group", "All n (0 / 1)", "Development n (0 / 1)", "Frozen holdout n (0 / 1)", "Small"),
        [(group["age_group"], *(f"{c['n']} ({c['class_0']} / {c['class_1']})"
          for c in group["counts"].values()), "Yes" if group["small"] else "No") for group in groups],
    )
    performance = table(
        ("Age group", "Frozen metric", "Estimate", "95% percentile interval", "Valid draws", "Seed"),
        [(group["age_group"], METRIC_LABELS[name], number(value["estimate"]), interval(value),
          f"{value['valid']:,}", group["seed"])
         for group in groups for name, value in group["metrics"].items()],
    )
    return f"""# Exploratory age-group analysis

{results['holdout_limitation']}

Age groups were fixed before performance calculations at 21–29, 30–49, and 50+. Counts below are followed by counts for Outcome 0 and Outcome 1. A frozen holdout subgroup is flagged as small when it has fewer than 30 rows or fewer than 10 observations of either class.

{counts}

Performance uses the existing Stage 1 predictions joined to age by the verified dataset row index. Each subgroup used 10,000 paired row-bootstrap draws within that subgroup. Single-class ROC-AUC draws and recall draws with no Outcome 1 rows are excluded. These are separate descriptive intervals without multiplicity correction.

{performance}

The subgroup results are exploratory summaries of a small historical cohort. The estimates can change substantially with a few records. Differences can reflect class composition, sampling variation, measurement patterns, or other factors. The analysis does not support fairness, clinical validity, or generalizability claims.
"""


def robustness_report(results):
    checks = results["robustness"]
    invalid = table(("Invalid synthetic case", "Stage 1 API error"), checks["rejections"].items())
    normal = checks["zero_pregnancies"]
    missing = checks["explicit_missing"]
    return f"""# Inference robustness

{results['holdout_limitation']} Input checks used synthetic values and the exact hash-verified Stage 1 pipeline.

The inference API prepares measurements in the frozen schema's canonical order ({', '.join(checks['canonical_order'])}). Reversing dictionary key order produced the same result. A synthetic input with zero pregnancies produced historical label {normal['predicted_outcome']} and margin {number(normal['model_score'])}, matching the pipeline's direct prediction. Explicit nulls for the five measurements that allow missing values matched the equivalent zero-sentinel input, with label {missing['predicted_outcome']} and margin {number(missing['model_score'])}. The development-fit imputer supplies those medians. Every input field name is required.

{invalid}

Bounds are software input guardrails. They do not establish whether an observation is clinically plausible. The model score is a signed decision margin for the dataset label and is not a probability.
"""


def save_threshold_figure(path, thresholds):
    figure = Figure(figsize=(11, 4.3), layout="constrained")
    pr, axis = figure.subplots(1, 2)
    curve = thresholds["precision_recall"]
    pr.step(curve["recall"], curve["precision"], where="post", color="#21618c")
    pr.set(xlabel="Outcome 1 recall", ylabel="Outcome 1 precision", title="Precision–recall")
    points = thresholds["curve"]
    scores = [point["threshold"] for point in points]
    for key, label in (("positive_precision", "Precision"), ("positive_recall", "Recall"),
                       ("negative_recall", "Specificity"), ("positive_f1", "Outcome 1 F1")):
        axis.step(scores, [point[key] for point in points], where="post", label=label)
    for item in thresholds["comparison"]:
        axis.axvline(item["threshold"], color="0.65", linewidth=0.7, linestyle="--")
    axis.legend(loc="lower right")
    axis.set(xlabel="Class-1 margin threshold", ylabel="Metric value", title="Threshold performance")
    for ax in (pr, axis):
        ax.set(ylim=(0, 1.03))
        ax.grid(alpha=0.25)
    figure.suptitle("Development out-of-fold predictions")
    FigureCanvasAgg(figure).print_figure(path, dpi=140)


def save_calibration_figure(path, calibration):
    figure = Figure(figsize=(9, 4.8), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, title, result in zip(axes, ("Native logistic output", "Nested sigmoid"),
                                   calibration.values(), strict=True):
        bins = [item for item in result["bins"] if item["count"]]
        axis.plot([0, 1], [0, 1], color="0.65", linestyle="--")
        axis.plot([item["mean_output"] for item in bins],
                  [item["observed_fraction"] for item in bins], "o-", color="#21618c")
        for item in bins:
            axis.annotate(str(item["count"]), (item["mean_output"], item["observed_fraction"]),
                          xytext=(5, 2), textcoords="offset points")
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean class-1 output", title=title, aspect="equal")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Observed Outcome 1 fraction")
    figure.suptitle("Development reliability · annotations are bin counts")
    FigureCanvasAgg(figure).print_figure(path, dpi=140)


def write_reports(output, results):
    documents = {
        "statistical_evaluation.md": statistical_report,
        "threshold_analysis.md": threshold_report,
        "feature_analysis.md": feature_report,
        "subgroup_analysis.md": subgroup_report,
        "robustness_report.md": robustness_report,
    }
    for name, render in documents.items():
        (output / name).write_text(render(results), encoding="utf-8")
    with rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        save_threshold_figure(output / "development_thresholds.png", results["thresholds"])
        save_calibration_figure(output / "calibration_reliability.png", results["calibration"])
