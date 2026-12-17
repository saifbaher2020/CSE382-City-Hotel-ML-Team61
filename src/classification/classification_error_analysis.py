import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from classification_paths import ROOT, OUTPUTS
FOLDER = ROOT
SHARED = ROOT  # Shared preprocessing/data are in the team repository.


def main():
    selection = json.loads((OUTPUTS / "selection/model_selection.json").read_text())
    prediction_path = (FOLDER / selection["pipeline_path_relative_to_classification"]).parent / "validation_predictions.csv"
    data_path, split_path = SHARED / "data/H2.csv", SHARED / "outputs/splits/split_assignments.csv"
    for path, expected in [(data_path, selection["dataset_sha256"]), (split_path, selection["split_assignments_sha256"])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original input file changed: {path}")
    data, splits = pd.read_csv(data_path), pd.read_csv(split_path)
    eligibility = pd.read_csv(SHARED / "outputs/audit/modeling_eligibility.csv")
    pred = pd.read_csv(prediction_path).sort_values("OriginalRowIndex")
    expected_rows = splits.loc[splits.Partition.eq("Validation") & eligibility.Eligible, "OriginalRowIndex"]
    np.testing.assert_array_equal(pred.OriginalRowIndex, expected_rows)  # Only the existing eligible validation rows are analyzed.
    if pred.OriginalRowIndex.duplicated().any() or len(pred) != 11284:
        raise ValueError("Unexpected validation records.")
    booking = data.loc[pred.OriginalRowIndex].reset_index(drop=True)
    pred = pred.reset_index(drop=True)
    np.testing.assert_array_equal(pred.ActualIsCanceled, booking.IsCanceled)
    np.testing.assert_array_equal(pred.Prediction, (pred.Probability >= selection["threshold"]).astype(int))
    analysis = pred.copy()
    analysis["LeadTimeGroup"] = pd.cut(booking.LeadTime, [-np.inf, 7, 30, 90, 180, np.inf], labels=["0-7 days", "8-30 days", "31-90 days", "91-180 days", "181+ days"])
    analysis["StayLengthGroup"] = pd.cut(booking.StaysInWeekendNights + booking.StaysInWeekNights, [-np.inf, 1, 3, 7, np.inf], labels=["1 night", "2-3 nights", "4-7 nights", "8+ nights"])
    analysis["BookingChannel"] = booking.DistributionChannel.astype("string").str.strip().fillna("Unknown")  # Trim display labels for analysis only; model inputs are unchanged.
    actual, predicted = analysis.ActualIsCanceled, analysis.Prediction
    analysis["TP"], analysis["TN"] = actual.eq(1) & predicted.eq(1), actual.eq(0) & predicted.eq(0)
    analysis["FP"], analysis["FN"] = actual.eq(0) & predicted.eq(1), actual.eq(1) & predicted.eq(0)
    analysis["ErrorType"] = np.select([analysis.FP, analysis.FN], ["False positive", "False negative"], default="Correct")
    output = OUTPUTS / "error_analysis" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)  # Preserve previous analysis runs.
    tables = []
    for column in ["LeadTimeGroup", "StayLengthGroup", "BookingChannel"]:
        summary = analysis.groupby(column, observed=True).agg(Rows=("Prediction", "size"), TP=("TP", "sum"), TN=("TN", "sum"), FP=("FP", "sum"), FN=("FN", "sum")).reset_index()
        summary = summary.rename(columns={column: "Group"})
        canceled, not_canceled = summary.TP + summary.FN, summary.TN + summary.FP
        summary["ActualCanceled"], summary["ActualNotCanceled"] = canceled, not_canceled
        summary["ErrorRate"] = (summary.FP + summary.FN) / summary.Rows
        summary["Precision"] = summary.TP / (summary.TP + summary.FP).replace(0, np.nan)
        summary["Recall"] = summary.TP / canceled.replace(0, np.nan)
        summary["F1"] = 2 * summary.TP / (2 * summary.TP + summary.FP + summary.FN).replace(0, np.nan)
        summary["FalsePositiveRate"] = summary.FP / not_canceled.replace(0, np.nan)  # Denominator: actual non-canceled bookings.
        summary["FalseNegativeRate"] = summary.FN / canceled.replace(0, np.nan)  # Denominator: actual canceled bookings.
        summary["AdequateSupport"] = summary.Rows.ge(100) & canceled.ge(30) & not_canceled.ge(30)  # A descriptive reporting flag, not a statistical significance test.
        summary.insert(0, "Dimension", column)
        if int(summary.Rows.sum()) != len(analysis):
            raise ValueError(f"Missing or overlapping groups in {column}.")
        summary.to_csv(output / f"{column}.csv", index=False)
        tables.append(summary)
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(output / "group_error_summary.csv", index=False)
    analysis.to_csv(output / "validation_error_details.csv", index=False)
    analysis.loc[analysis.ErrorType.ne("Correct")].to_csv(output / "misclassified_bookings.csv", index=False)
    counts = {name: int(analysis[name].sum()) for name in ["TP", "TN", "FP", "FN"]}
    if (counts["FP"], counts["FN"]) != (1357, 799):
        raise ValueError("Counts differ from the recorded selected-model validation evaluation.")
    manifest = {"partition": "Validation", "rows": len(analysis), "threshold": selection["threshold"], "counts": counts,
                "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(), "training_performed": False, "test_evaluated": False,
                "notes": "Descriptive subgroup analysis only. No causal claims, significance tests, threshold changes or model changes. Zero denominators are blank/undefined."}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "summary.txt").write_text(combined.round(4).to_string(index=False) + "\n\n" + manifest["notes"], encoding="utf-8")
    print(combined[["Dimension", "Group", "Rows", "FP", "FN", "ErrorRate", "F1", "AdequateSupport"]].round(4).to_string(index=False))
    print(f"\nSaved in: {output}\nNo training, model loading, threshold changes or test evaluation performed.")


if __name__ == "__main__":
    main()
