import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening desktop windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve

from classification_paths import ROOT, OUTPUTS
FOLDER = ROOT
SHARED = ROOT  # Shared preprocessing and data live in this repository.
NAMES = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AveragePrecision"]


def main():
    baseline_runs = sorted((OUTPUTS / "baselines").glob("*/metrics.csv"))
    if not baseline_runs:
        raise FileNotFoundError("Run classification_baselines.py first.")
    baseline = baseline_runs[-1].parent  # Use the most recent completed baseline run.
    baseline_config = json.loads((baseline / "configuration.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(baseline / "cv_assignments.csv").sort_values("OriginalRowIndex").reset_index(drop=True)
    rows, errors, sources, predictions = [], [], {}, {}
    reference_labels = None
    best_settings = {}

    for model in ["dummy", *NAMES]:
        for stage in (["Baseline"] if model == "dummy" else ["Baseline", "Tuned"]):
            run = baseline
            if stage == "Tuned":
                candidates = sorted((OUTPUTS / "tuning").glob(f"*/{model}/best_parameters.json"))
                completed = [path for path in candidates if (path.parent.parent / "metrics.csv").exists()]
                if not completed:
                    raise FileNotFoundError(f"No completed tuning run for {model}.")
                run = completed[-1].parent.parent
                config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
                if config.get("smoke") or config["features"] != baseline_config["features"] or config["threshold"] != baseline_config["threshold"]:
                    raise ValueError(f"Incompatible tuning configuration for {model}.")
                tuned_folds = pd.read_csv(run / "cv_assignments.csv").sort_values("OriginalRowIndex").reset_index(drop=True)
                pd.testing.assert_frame_equal(folds, tuned_folds)  # Compare results only when the grouped CV folds match.
                best_settings[model] = json.loads((run / model / "best_parameters.json").read_text(encoding="utf-8"))
            metrics = pd.read_csv(run / "metrics.csv").set_index("Model").loc[model].to_dict()
            pred = pd.read_csv(run / model / "validation_predictions.csv").sort_values("OriginalRowIndex").reset_index(drop=True)
            labels = pred[["OriginalRowIndex", "ActualIsCanceled"]]
            if pred.OriginalRowIndex.duplicated().any() or len(pred) != 11284:
                raise ValueError(f"Unexpected validation rows for {model} {stage}.")
            if reference_labels is None:
                reference_labels = labels
            pd.testing.assert_frame_equal(reference_labels, labels)  # Every model must be evaluated on identical validation records.
            actual, predicted, probability = pred.ActualIsCanceled, pred.Prediction, pred.Probability
            if not np.isfinite(probability).all() or not probability.between(0, 1).all():
                raise ValueError("Invalid saved probabilities.")
            np.testing.assert_array_equal(predicted, (probability >= 0.5).astype(int))
            calculated = {"Accuracy": accuracy_score(actual, predicted), "Precision": precision_score(actual, predicted, zero_division=0),
                          "Recall": recall_score(actual, predicted, zero_division=0), "F1": f1_score(actual, predicted, zero_division=0),
                          "ROC_AUC": roc_auc_score(actual, probability), "AveragePrecision": average_precision_score(actual, probability)}
            for metric, value in calculated.items():
                np.testing.assert_allclose(value, metrics[metric], rtol=1e-8, atol=1e-8)  # Recompute metrics from predictions instead of trusting summary files alone.
            label = f"{NAMES.get(model, 'Dummy')} - {stage}"
            rows.append({"Model": model, "Stage": stage, "Label": label, **metrics, "SourceRun": str(run)})
            tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
            errors.append({"Model": model, "Stage": stage, "TrueNegatives": tn, "FalsePositives": fp, "FalseNegatives": fn, "TruePositives": tp})
            predictions[(model, stage)] = pred
            sources[label] = str(run)

    table = pd.DataFrame(rows)
    output = OUTPUTS / "comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / "all_models_comparison.csv", index=False)
    pd.DataFrame(errors).to_csv(output / "error_counts.csv", index=False)
    (output / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    (output / "best_parameters.json").write_text(json.dumps(best_settings, indent=2), encoding="utf-8")
    changes = []
    for model in NAMES:
        base = table[(table.Model == model) & (table.Stage == "Baseline")].iloc[0]
        tuned = table[(table.Model == model) & (table.Stage == "Tuned")].iloc[0]
        changes.append({"Model": model, **{metric + "_ChangePercentagePoints": 100 * (tuned[metric] - base[metric]) for metric in [*METRICS, "CV_F1_Mean"]}})
    pd.DataFrame(changes).to_csv(output / "tuning_improvements.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    x = np.arange(3)
    for ax, metric in zip(axes.flat, ["CV_F1_Mean", "F1", "Precision", "Recall", "Accuracy", "ROC_AUC"]):
        for stage, offset, color in [("Baseline", -0.19, "#8495a7"), ("Tuned", 0.19, "#168575")]:
            values = [table[(table.Model == model) & (table.Stage == stage)].iloc[0][metric] for model in NAMES]
            bars = ax.bar(x + offset, values, width=0.36, label=stage, color=color)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        ax.set_xticks(x, ["Logistic\nRegression", "Decision\nTree", "Random\nForest"])
        ax.set_ylim(0, 1.05)
        ax.set_title("Grouped CV F1" if metric == "CV_F1_Mean" else "Validation " + metric.replace("_", "-"))
        ax.legend(fontsize=8)
    fig.suptitle("Classification: baseline versus tuned", fontsize=16)
    fig.tight_layout()
    fig.savefig(output / "baseline_vs_tuned.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for column, model in enumerate(NAMES):
        for row, stage in enumerate(["Baseline", "Tuned"]):
            ax = axes[row, column]
            pred = predictions[(model, stage)]
            matrix = confusion_matrix(pred.ActualIsCanceled, pred.Prediction, labels=[0, 1])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(pred))
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=13)
            ax.set_xticks([0, 1], ["Not canceled", "Canceled"])
            ax.set_yticks([0, 1], ["Not canceled", "Canceled"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Actual label")
            ax.set_title(f"{NAMES[model]} - {stage}")
    fig.suptitle("Validation confusion matrices", fontsize=16)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = ["#3165ad", "#bd711b", "#168575"]
    for color, model in zip(colors, NAMES):
        for stage, style in [("Baseline", "--"), ("Tuned", "-")]:
            pred = predictions[(model, stage)]
            row = table[(table.Model == model) & (table.Stage == stage)].iloc[0]
            fpr, tpr, _ = roc_curve(pred.ActualIsCanceled, pred.Probability)
            precision, recall, _ = precision_recall_curve(pred.ActualIsCanceled, pred.Probability)
            axes[0].plot(fpr, tpr, linestyle=style, color=color, label=f"{NAMES[model]} {stage} ({row.ROC_AUC:.3f})")
            axes[1].plot(recall, precision, linestyle=style, color=color, label=f"{NAMES[model]} {stage} (AP {row.AveragePrecision:.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="Chance reference")
    axes[1].axhline(reference_labels.ActualIsCanceled.mean(), linestyle=":", color="gray", label="Cancellation prevalence")
    for ax, title, xlabel, ylabel in [(axes[0], "Validation ROC curves", "False positive rate", "True positive rate"),
                                     (axes[1], "Validation precision-recall curves", "Recall", "Precision")]:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8, loc="lower right" if ax == axes[0] else "lower left")
    fig.tight_layout()
    fig.savefig(output / "roc_and_precision_recall.png", dpi=180)
    plt.close(fig)

    tuned = table[table.Stage == "Tuned"].copy()
    tuned["TrainingMinusCVF1"] = tuned.TrainingF1 - tuned.CV_F1_Mean
    tuned[["Model", "TrainingF1", "CV_F1_Mean", "CV_F1_Std", "F1", "TrainingMinusCVF1"]].to_csv(output / "overfitting_check.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for metric, offset, title in [("TrainingF1", -0.25, "Mean CV-fold training F1"), ("CV_F1_Mean", 0, "Mean held-out CV F1"), ("F1", 0.25, "Validation F1")]:
        bars = axes[0].bar(x + offset, tuned[metric], width=0.24, label=title)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    axes[0].set_xticks(x, ["Logistic\nRegression", "Decision\nTree", "Random\nForest"])
    axes[0].set(title="Tuned models: training versus evaluation", ylabel="F1", ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    real = table[table.Model != "dummy"]
    axes[1].barh(real.Label, real.TrainingSeconds, color="#3165ad")
    axes[1].set(title="Final full-training fit time (excludes CV/search)", xlabel="Seconds (log scale)", xscale="log")
    fig.tight_layout()
    fig.savefig(output / "overfitting_and_training_time.png", dpi=180)
    plt.close(fig)
    table[["Model", "Stage", "TrainingSeconds", "CVTrainingSeconds", "SearchSeconds"]].to_csv(output / "runtime_comparison.csv", index=False)  # Search time includes candidate evaluation and final refit; final-fit time is reported separately.

    winner = real.loc[real.CV_F1_Mean.idxmax()]  # Rank baseline and tuned candidates using the declared mean CV F1 criterion.
    summary = ["Classification comparison - validation and grouped CV only", "",
               table[["Label", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_F1_Mean"]].round(4).to_string(index=False), "",
               f"Leading candidate by mean grouped CV F1: {winner.Label}", f"Mean CV F1: {winner.CV_F1_Mean:.4f}; validation F1: {winner.F1:.4f}",
               "Tuning gains and training-versus-CV gaps are descriptive; they are not statistical significance tests.",
               "Fold preprocessing was fitted on training folds only in the original training scripts.",
               "Class weighting can increase recall while reducing precision or accuracy.",
               "PCA/LDA coordination, final selection, and final-test evaluation remain separate steps.",
               "This script reads saved metrics and validation predictions. No models were loaded or retrained; no test evaluation was performed."]
    (output / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary), flush=True)
    print(f"\nComparison saved in: {output}", flush=True)


if __name__ == "__main__":
    main()
