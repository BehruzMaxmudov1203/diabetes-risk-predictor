"""Render benchmark figures from recorded metrics and predictions."""

import csv
import json

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve


FIGURE_NAMES = ("cv_scores.png", "holdout_evaluation.png")


def render_figures(run_dir):
    results = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    with (run_dir / "holdout_predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        plot_cv(results["cv"], run_dir / FIGURE_NAMES[0])
        plot_holdout(results["holdout"], predictions, run_dir / FIGURE_NAMES[1])


def plot_cv(cv, path):
    figure = Figure(figsize=(10, 4), layout="constrained")
    ax_f1, ax_auc = figure.subplots(1, 2, sharey=True)
    names = list(cv)
    for ax, metric, title in [(ax_f1, "macro_f1", "Macro F1"), (ax_auc, "roc_auc", "ROC-AUC")]:
        ax.errorbar(
            [cv[name][metric]["mean"] for name in names], names,
            xerr=[cv[name][metric]["std"] for name in names],
            ls="none", marker="o", color="#21618c", capsize=4,
        )
        ax.set(xlabel=f"Mean {title} ± fold SD", xlim=(0, 1))
        ax.grid(axis="x", alpha=0.25)
    figure.suptitle("Development cross-validation · five stratified folds")
    FigureCanvasAgg(figure).print_figure(path, dpi=140)


def plot_holdout(holdout, predictions, path):
    figure = Figure(figsize=(12, 4), layout="constrained")
    matrix, roc, pr = figure.subplots(1, 3)
    counts = holdout["confusion_matrix"]
    matrix.imshow(counts, cmap="Blues")
    for row in range(2):
        for column in range(2):
            count = counts[row][column]
            color = "white" if count > max(map(max, counts)) / 2 else "#152638"
            matrix.text(column, row, str(count), ha="center", va="center", color=color)
    matrix.set(
        title="Confusion matrix", xlabel="Predicted Outcome", ylabel="Recorded Outcome",
        xticks=[0, 1], yticks=[0, 1],
    )

    actual = [int(row["outcome"]) for row in predictions]
    scores = [float(row["model_score"]) for row in predictions]
    fpr, tpr, _ = roc_curve(actual, scores)
    roc.plot(fpr, tpr, color="#21618c", label=f'ROC-AUC {holdout["roc_auc"]:.3f}')
    roc.plot([0, 1], [0, 1], color="0.55", ls="--")
    roc.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    roc.legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(actual, scores)
    pr.step(recall, precision, where="post", color="#21618c",
            label=f'Average precision {holdout["average_precision"]:.3f}')
    pr.axhline(sum(actual) / len(actual), color="0.55", ls="--", label="Class 1 prevalence")
    pr.set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    pr.legend(loc="lower left")

    for ax in (roc, pr):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.25)
    figure.suptitle(f"Selected model · {len(actual)}-row holdout")
    FigureCanvasAgg(figure).print_figure(path, dpi=140)
