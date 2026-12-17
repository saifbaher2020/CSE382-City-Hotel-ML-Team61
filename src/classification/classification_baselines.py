import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from classification_paths import ROOT, OUTPUTS
FOLDER = ROOT
SHARED = ROOT  # Shared preprocessing and data live in this repository.
sys.path.insert(0, str(SHARED / "src" / "preprocessing"))  # Reuse the team's preprocessing without copying or changing it.
from modeling_pipeline import make_cv
from optimized_pipeline import load_optimized_development, make_optimized_pipeline


def main(check_only=False):
    X_train, y_train, X_val, y_val, groups = load_optimized_development("classification")  # Preserve existing features, eligibility rules, and splits.
    cv = make_cv("classification", n_splits=5)
    folds = list(cv.split(X_train, y_train, groups))  # Use exactly the same grouped folds for every classifier.
    for train_rows, held_out_rows in folds:
        if not set(groups[train_rows]).isdisjoint(groups[held_out_rows]):
            raise ValueError("An identical-record group crosses CV folds.")
    print(f"Training: {X_train.shape}; validation: {X_val.shape}; CV folds: {len(folds)}", flush=True)
    print("Training class counts:", y_train.value_counts().sort_index().to_dict(), flush=True)
    if check_only:
        print("Setup check passed. No models trained and no test evaluation performed.")
        return

    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),  # Reference only; does not count toward the three classifiers.
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42, class_weight=None),
        "decision_tree": DecisionTreeClassifier(random_state=42, class_weight=None),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2, class_weight=None),
    }
    scoring = {"Accuracy": "accuracy", "Precision": make_scorer(precision_score, zero_division=0),
               "Recall": make_scorer(recall_score, zero_division=0), "F1": make_scorer(f1_score, zero_division=0), "ROC_AUC": "roc_auc"}
    output = OUTPUTS / "baselines" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # Keep every run in a new folder.
    output.mkdir(parents=True, exist_ok=False)
    split_records = []
    for fold_number, (_, held_out_rows) in enumerate(folds, start=1):
        for position in held_out_rows:
            split_records.append({"OriginalRowIndex": int(X_train.index[position]), "Fold": fold_number})
    pd.DataFrame(split_records).to_csv(output / "cv_assignments.csv", index=False)
    results = []
    cv_results = []
    config = {"seed": 42, "cv_folds": 5, "selection_metric": "F1", "threshold": 0.5, "class_weight": None,
              "features": list(X_train.columns), "shared_project": str(SHARED), "models": {name: model.get_params() for name, model in models.items()}}
    (output / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for name, model in models.items():
        print(f"\nEvaluating {name}...", flush=True)
        pipeline = make_optimized_pipeline("classification", model)  # Preprocessing is fitted inside each CV training fold.
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=scoring, n_jobs=1, error_score="raise")
        for fold_number in range(len(folds)):
            cv_results.append({"Model": name, "Fold": fold_number + 1,
                               **{metric: float(scores[f"test_{metric}"][fold_number]) for metric in scoring}})
        start = perf_counter()
        pipeline.fit(X_train, y_train)  # Fit the complete pipeline on the full training partition after CV.
        training_seconds = perf_counter() - start
        probabilities = pipeline.predict_proba(X_val)[:, 1]  # Estimate the probability of cancellation.
        predictions = (probabilities >= 0.5).astype(int)  # Use the same decision threshold for every classifier.
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Non-finite probabilities from {name}")
        row = {"Model": name, "TrainingRows": len(X_train), "ValidationRows": len(X_val), "InputFeatures": X_train.shape[1],
               "TrainingSeconds": training_seconds, "CVTrainingSeconds": float(scores["fit_time"].sum()),
               "Accuracy": accuracy_score(y_val, predictions), "Precision": precision_score(y_val, predictions, zero_division=0),
               "Recall": recall_score(y_val, predictions, zero_division=0), "F1": f1_score(y_val, predictions, zero_division=0),
               "ROC_AUC": roc_auc_score(y_val, probabilities), "AveragePrecision": average_precision_score(y_val, probabilities)}
        for metric in scoring:
            row[f"CV_{metric}_Mean"] = float(scores[f"test_{metric}"].mean())
            row[f"CV_{metric}_Std"] = float(scores[f"test_{metric}"].std(ddof=1))
        model_folder = output / name
        model_folder.mkdir()
        pd.DataFrame({"OriginalRowIndex": X_val.index, "ActualIsCanceled": y_val.to_numpy(), "Prediction": predictions,
                      "Probability": probabilities}).to_csv(model_folder / "validation_predictions.csv", index=False)
        pd.DataFrame(confusion_matrix(y_val, predictions, labels=[0, 1]), index=["Actual_0", "Actual_1"],
                     columns=["Predicted_0", "Predicted_1"]).to_csv(model_folder / "confusion_matrix.csv")
        joblib.dump(pipeline, model_folder / "pipeline.joblib", compress=3)  # Save preprocessing and classifier together.
        reloaded = joblib.load(model_folder / "pipeline.joblib")
        np.testing.assert_allclose(probabilities[:20], reloaded.predict_proba(X_val.iloc[:20])[:, 1])  # Check that the saved pipeline reproduces predictions.
        results.append(row)
        pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(cv_results).to_csv(output / "cv_metrics.csv", index=False)
        print(f"Validation F1: {row['F1']:.4f}; mean CV F1: {row['CV_F1_Mean']:.4f}", flush=True)

    print("\n", pd.DataFrame(results)[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_F1_Mean"]].round(4).to_string(index=False))
    print(f"\nResults saved in: {output}")
    print("Baseline stage complete. Final test performance was not evaluated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classification baselines using the existing Team 61 preprocessing.")
    parser.add_argument("--check", action="store_true", help="Verify data loading and grouped folds without training.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):  # Limit CPU usage while training and evaluating models.
        main(check_only=args.check)
