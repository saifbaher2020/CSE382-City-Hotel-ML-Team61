import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from classification_paths import ROOT, OUTPUTS
FOLDER = ROOT
SHARED = ROOT  # Shared preprocessing and data live in this repository.
sys.path.insert(0, str(SHARED / "src" / "preprocessing"))  # Import the existing team preprocessing without editing it.
from modeling_pipeline import make_cv
from optimized_pipeline import load_optimized_development, make_optimized_pipeline


def main(selected_model="all", check_only=False, smoke=False):
    X_train, y_train, X_val, y_val, groups = load_optimized_development("classification")  # Reuse the original partitions and 18-feature policy.
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42, n_jobs=2),
    }
    grids = {
        "logistic_regression": {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        "decision_tree": {"model__max_depth": [5, 10, 20, None], "model__min_samples_leaf": [1, 5, 20], "model__class_weight": [None, "balanced"]},
        "random_forest": {"model__n_estimators": [100, 200], "model__max_depth": [5, 10, 20, None],
                          "model__min_samples_leaf": [1, 5], "model__class_weight": [None, "balanced"]},
    }  # model__ sends each setting to the classifier inside the pipeline.
    if selected_model != "all":
        models = {selected_model: models[selected_model]}  # Allow one classifier to be tuned at a time.
    if smoke:
        X_train, y_train, groups = X_train.iloc[:1200], y_train.iloc[:1200], groups[:1200]
        X_val, y_val = X_val.iloc[:200], y_val.iloc[:200]  # Small verification only; not a valid model comparison.
        grids = {name: {"model__class_weight": [None, "balanced"]} for name in models}
        if "random_forest" in models:
            models["random_forest"].set_params(n_estimators=5, max_depth=3)

    folds = list(make_cv("classification", n_splits=2 if smoke else 5).split(X_train, y_train, groups))
    assignments = []
    for number, (train_rows, held_out_rows) in enumerate(folds, start=1):
        if not set(groups[train_rows]).isdisjoint(groups[held_out_rows]):
            raise ValueError("An identical-record group crosses CV folds.")
        assignments.extend({"OriginalRowIndex": int(X_train.index[position]), "Fold": number} for position in held_out_rows)
    fold_table = pd.DataFrame(assignments).sort_values("OriginalRowIndex").reset_index(drop=True)
    baseline_files = sorted((OUTPUTS / "baselines").glob("*/cv_assignments.csv"))
    if baseline_files and not smoke:
        baseline_folds = pd.read_csv(baseline_files[-1]).sort_values("OriginalRowIndex").reset_index(drop=True)
        pd.testing.assert_frame_equal(fold_table, baseline_folds)  # Confirm tuning uses the same folds as the saved baseline run.

    print(f"Training: {X_train.shape}; validation: {X_val.shape}; grouped folds: {len(folds)}", flush=True)
    for name in models:
        combinations = 1
        for values in grids[name].values():
            combinations *= len(values)
        print(f"{name}: {combinations} configurations, {combinations * len(folds)} CV fits + 1 final refit", flush=True)
    if check_only:
        print("Setup check passed. No search, training, or final test evaluation performed.")
        return

    output = OUTPUTS / ("diagnostics" if smoke else "tuning") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)  # A new run folder preserves all previous results.
    fold_table.to_csv(output / "cv_assignments.csv", index=False)
    config = {"seed": 42, "cv_folds": len(folds), "selection_metric": "F1", "threshold": 0.5, "smoke": smoke,
              "features": list(X_train.columns), "shared_project": str(SHARED),
              "search_spaces": {name: grids[name] for name in models}, "models": {name: model.get_params() for name, model in models.items()}}
    (output / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    scoring = {"Accuracy": "accuracy", "Precision": make_scorer(precision_score, zero_division=0),
               "Recall": make_scorer(recall_score, zero_division=0), "F1": make_scorer(f1_score, zero_division=0), "ROC_AUC": "roc_auc"}
    rows = []

    for name, model in models.items():
        print(f"\nTuning {name}...", flush=True)
        pipeline = make_optimized_pipeline("classification", model)  # Each CV fold learns its own preprocessing from its training portion.
        search = GridSearchCV(pipeline, grids[name], scoring=scoring, refit="F1", cv=folds,
                              n_jobs=1, verbose=2, return_train_score=True, error_score="raise")  # Select by mean CV F1; show progress after every fit.
        start = perf_counter()
        search.fit(X_train, y_train)  # Search only training data, then refit the winning configuration on all training rows.
        search_seconds = perf_counter() - start
        best_pipeline = search.best_estimator_
        folder = output / name
        folder.mkdir()
        pd.DataFrame(search.cv_results_).to_csv(folder / "search_results.csv", index=False)  # Keep settings and scores for every candidate, not only the winner.
        probabilities = best_pipeline.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)  # Match the validation threshold used in the baseline script.
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Non-finite probabilities from {name}")
        best_index = search.best_index_
        row = {"Model": name, "TrainingRows": len(X_train), "ValidationRows": len(X_val), "InputFeatures": X_train.shape[1],
               "Configurations": len(search.cv_results_["params"]), "SearchSeconds": search_seconds, "TrainingSeconds": search.refit_time_,
               "Accuracy": accuracy_score(y_val, predictions), "Precision": precision_score(y_val, predictions, zero_division=0),
               "Recall": recall_score(y_val, predictions, zero_division=0), "F1": f1_score(y_val, predictions, zero_division=0),
               "ROC_AUC": roc_auc_score(y_val, probabilities), "AveragePrecision": average_precision_score(y_val, probabilities)}
        for metric in scoring:
            row[f"CV_{metric}_Mean"] = float(search.cv_results_[f"mean_test_{metric}"][best_index])
            fold_scores = [search.cv_results_[f"split{number}_test_{metric}"][best_index] for number in range(len(folds))]
            row[f"CV_{metric}_Std"] = float(np.std(fold_scores, ddof=1))  # Use sample standard deviation, as in the baseline summary.
        row["TrainingF1"] = float(search.cv_results_["mean_train_F1"][best_index])  # Compare fold training F1 with held-out CV F1 to investigate overfitting.
        best_config = {"best_params": search.best_params_, "best_cv_f1": search.best_score_, "selection_metric": "F1", "smoke": smoke}
        (folder / "best_parameters.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")
        pd.DataFrame({"OriginalRowIndex": X_val.index, "ActualIsCanceled": y_val.to_numpy(), "Prediction": predictions,
                      "Probability": probabilities}).to_csv(folder / "validation_predictions.csv", index=False)
        pd.DataFrame(confusion_matrix(y_val, predictions, labels=[0, 1]), index=["Actual_0", "Actual_1"],
                     columns=["Predicted_0", "Predicted_1"]).to_csv(folder / "confusion_matrix.csv")
        joblib.dump(best_pipeline, folder / "pipeline.joblib", compress=3)  # Save the winning classifier and fitted preprocessing together.
        reloaded = joblib.load(folder / "pipeline.joblib")
        np.testing.assert_allclose(probabilities[:20], reloaded.predict_proba(X_val.iloc[:20])[:, 1])
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
        print("Best settings:", search.best_params_, flush=True)
        print(f"Mean CV F1: {search.best_score_:.4f}; validation F1: {row['F1']:.4f}", flush=True)

    print("\n", pd.DataFrame(rows)[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_F1_Mean"]].round(4).to_string(index=False))
    print(f"\nResults saved in: {output}")
    print("SMOKE CHECK ONLY: these scores are not report results." if smoke else "Tuning complete. Final test performance was not evaluated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune classification models using training-only grouped CV.")
    parser.add_argument("--model", choices=["all", "logistic_regression", "decision_tree", "random_forest"], default="all")
    parser.add_argument("--check", action="store_true", help="Verify inputs, folds, and search sizes without training.")
    parser.add_argument("--smoke", action="store_true", help="Run a small verification search, saved separately from real tuning results.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.model, args.check, args.smoke)
