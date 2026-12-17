import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures without opening windows on the laptop.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from classification_paths import ROOT, OUTPUTS
FOLDER = ROOT
SHARED = ROOT  # Shared preprocessing and data live in this repository.
sys.path.insert(0, str(SHARED / "src" / "preprocessing"))
from optimized_pipeline import prepare_features


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()  # Fingerprint a file to detect changes after model selection.


def main():
    output = OUTPUTS / "final_test"
    if (output / "evaluation_complete.json").exists():
        print((output / "summary.txt").read_text(encoding="utf-8"))
        print("Final evaluation already exists; displayed saved results without evaluating again.")
        return
    selection_path = OUTPUTS / "selection" / "model_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_path = FOLDER / selection["pipeline_path_relative_to_classification"]
    data_path = SHARED / "data" / "H2.csv"
    split_path = SHARED / "outputs" / "splits" / "split_assignments.csv"
    eligibility_path = SHARED / "outputs" / "audit" / "modeling_eligibility.csv"
    for path, expected in [(model_path, selection["pipeline_sha256"]), (data_path, selection["dataset_sha256"]),
                           (split_path, selection["split_assignments_sha256"])]:
        if sha256(path) != expected:
            raise ValueError(f"File changed since model selection: {path}")

    data = pd.read_csv(data_path)
    splits = pd.read_csv(split_path)
    eligibility = pd.read_csv(eligibility_path)
    if data.shape != (79330, 31) or splits.OriginalRowIndex.tolist() != list(range(len(data))):
        raise ValueError("Dataset and frozen split assignments do not align.")
    if not splits[["OriginalRowIndex", "Partition"]].equals(eligibility[["OriginalRowIndex", "Partition"]]):
        raise ValueError("Eligibility rows do not match the frozen splits.")
    if set(splits.Partition) != {"Train", "Validation", "Test"} or not pd.api.types.is_bool_dtype(eligibility.Eligible):
        raise ValueError("Invalid partition names or eligibility flags.")
    eligible = ~(data[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3).eq(0)
                 | data[["StaysInWeekendNights", "StaysInWeekNights"]].sum(axis=1, min_count=2).eq(0))
    pd.testing.assert_series_equal(eligible, eligibility.Eligible, check_names=False)  # Apply the pre-existing eligibility rule without learning a new filter.
    groups = pd.util.hash_pandas_object(data, index=False)
    group_partitions = pd.DataFrame({"Group": groups, "Partition": splits.Partition}).groupby("Group").Partition.nunique()
    if group_partitions.max() != 1:
        raise ValueError("Identical full records cross partition boundaries.")
    test_rows = splits.Partition.eq("Test") & eligible
    if test_rows.sum() != 11261:
        raise ValueError("Unexpected eligible test row count.")

    raw_test = data.loc[test_rows].copy()
    ids = pd.read_csv(data_path, usecols=["Agent", "Company"], dtype=str, keep_default_na=False, na_filter=False)
    raw_test[["Agent", "Company"]] = ids.loc[raw_test.index, ["Agent", "Company"]]  # Preserve the original ID tokens for the shared feature-preparation function.
    X_test = prepare_features("classification", raw_test)
    y_test = raw_test.IsCanceled
    if list(X_test.columns) != selection["features"] or set(y_test.unique()) != {0, 1}:
        raise ValueError("Unexpected test input schema or cancellation labels.")
    pipeline = joblib.load(model_path)
    for parameter, value in selection["hyperparameters"].items():
        if pipeline.named_steps["model"].get_params()[parameter] != value:
            raise ValueError(f"Selected model setting differs: {parameter}")
    if list(pipeline.named_steps["preprocessor"].feature_names_in_) != selection["features"]:
        raise ValueError("Saved preprocessing expects different input features.")

    output.mkdir(parents=True, exist_ok=True)
    manifest = {"selected_model": selection["selected_model"], "pipeline_sha256": sha256(model_path),
                "selection_sha256": sha256(selection_path), "dataset_sha256": sha256(data_path), "splits_sha256": sha256(split_path),
                "eligibility_sha256": sha256(eligibility_path), "threshold": selection["threshold"], "test_rows": len(X_test),
                "training_performed": False, "test_used_for_selection": False}
    prediction_path = output / "test_predictions.csv"
    if prediction_path.exists():
        old_manifest = json.loads((output / "evaluation_manifest.json").read_text())
        if old_manifest != manifest:
            raise ValueError("An incomplete evaluation used different inputs. Existing files have been preserved.")
        saved = pd.read_csv(prediction_path)
        np.testing.assert_array_equal(saved.OriginalRowIndex, X_test.index)
        np.testing.assert_array_equal(saved.ActualIsCanceled, y_test)
        probabilities = saved.Probability.to_numpy()  # Resume report generation from saved predictions if a previous run was interrupted.
        prediction_seconds = None
    else:
        (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        start = perf_counter()
        probabilities = pipeline.predict_proba(X_test)[:, 1]  # Predict with the already-fitted pipeline; never call fit on the test data.
        prediction_seconds = perf_counter() - start
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Invalid test cancellation probabilities.")
    predictions = (probabilities >= selection["threshold"]).astype(int)  # Keep the threshold fixed before viewing test results.
    if not prediction_path.exists():
        pd.DataFrame({"OriginalRowIndex": X_test.index, "ActualIsCanceled": y_test.to_numpy(), "Prediction": predictions,
                      "Probability": probabilities}).to_csv(prediction_path, index=False)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    scores = {"Model": "Tuned Random Forest", "TestRows": len(X_test), "InputFeatures": X_test.shape[1], "Threshold": selection["threshold"],
              "Accuracy": accuracy_score(y_test, predictions), "Precision": precision_score(y_test, predictions, zero_division=0),
              "Recall": recall_score(y_test, predictions, zero_division=0), "F1": f1_score(y_test, predictions, zero_division=0),
              "ROC_AUC": roc_auc_score(y_test, probabilities), "AveragePrecision": average_precision_score(y_test, probabilities),
              "TrueNegatives": int(tn), "FalsePositives": int(fp), "FalseNegatives": int(fn), "TruePositives": int(tp), "PredictionSeconds": prediction_seconds}
    pd.DataFrame([scores]).to_csv(output / "test_metrics.csv", index=False)
    pd.DataFrame(matrix, index=["Actual_0", "Actual_1"], columns=["Predicted_0", "Predicted_1"]).to_csv(output / "confusion_matrix.csv")
    report = classification_report(y_test, predictions, labels=[0, 1], target_names=["Not canceled", "Canceled"], output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(output / "classification_report.csv")
    comparison = pd.DataFrame([{"Partition": "Validation", **selection["validation_metrics"]},
                               {"Partition": "Test", **{metric: scores[metric] for metric in selection["validation_metrics"]}}])
    comparison.to_csv(output / "validation_vs_test.csv", index=False)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=16, color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    axes[0].set_xticks([0, 1], ["Not canceled", "Canceled"])
    axes[0].set_yticks([0, 1], ["Not canceled", "Canceled"])
    axes[0].set(title="Final test confusion matrix", xlabel="Predicted label", ylabel="Actual label")
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    axes[1].plot(fpr, tpr, color="#168575", label=f"ROC-AUC = {scores['ROC_AUC']:.4f}")
    axes[1].plot([0, 1], [0, 1], ":", color="gray")
    axes[1].set(title="Final test ROC curve", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    axes[2].plot(recall, precision, color="#168575", label=f"Average precision = {scores['AveragePrecision']:.4f}")
    axes[2].axhline(y_test.mean(), linestyle=":", color="gray", label="Cancellation prevalence")
    axes[2].set(title="Final test precision-recall curve", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].legend()
    axes[2].legend()
    fig.suptitle(f"Selected Random Forest: {len(X_test):,} eligible test bookings", fontsize=15)
    fig.tight_layout()
    fig.savefig(output / "final_test_plots.png", dpi=180)
    plt.close(fig)
    shutil.copy2(selection_path, output / "model_selection.json")  # Preserve the decision made before observing test performance.
    shutil.copy2(model_path, output / "selected_pipeline.joblib")
    shutil.copy2(ROOT / "requirements-classification-lock.txt", output / "environment-lock.txt")
    source_folder = output / "source_snapshot"
    source_folder.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), source_folder / Path(__file__).name)
    shutil.copy2(Path(__file__).with_name("classification_paths.py"), source_folder / "classification_paths.py")
    for name in ["optimized_pipeline.py", "modeling_pipeline.py", "preprocessor.py", "handle_missing_values.py", "encode_categories.py", "scale_features.py"]:
        shutil.copy2(SHARED / "src" / "preprocessing" / name, source_folder / name)  # Keep the exact shared source files used by this evaluation.
    if sha256(model_path) != selection["pipeline_sha256"] or sha256(output / "selected_pipeline.joblib") != selection["pipeline_sha256"]:
        raise ValueError("Pipeline fingerprint verification failed after evaluation.")
    summary = "\n".join(["Final classification test evaluation: selected tuned Random Forest", "",
        pd.DataFrame([scores]).round(4).to_string(index=False), "", "Validation versus test:", comparison.round(4).to_string(index=False), "",
        "The selected model and threshold were fixed before test evaluation. No model was retrained.",
        "Test performance is now known; do not use this same test set to tune settings or select a replacement model.",
        "The model selection file is a historical snapshot; evaluation_complete.json records the completed test evaluation.",
        "Original data and frozen assignments remain in the shared Milestone1 repository; their fingerprints are in evaluation_manifest.json."])
    (output / "summary.txt").write_text(summary, encoding="utf-8")
    (output / "evaluation_complete.json").write_text(json.dumps({**manifest, "completed": True,
        "completed_at": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(), "script_sha256": sha256(Path(__file__)),
        "predictions_sha256": sha256(prediction_path), "metrics_sha256": sha256(output / "test_metrics.csv")}, indent=2), encoding="utf-8")
    print(summary, flush=True)
    print(f"\nAll final evaluation files saved in: {output}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
