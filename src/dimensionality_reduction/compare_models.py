import sys
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import joblib

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)
from threadpoolctl import threadpool_limits
from lda import create_lda

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline,
    make_cv
)

# Load data
X, y, X_val, y_val, groups = load_optimized_development(
    "classification"
)

folds = list(make_cv("classification", 5).split(X, y, groups))

# Use the selected PCA threshold
output = ROOT / "outputs/milestone2/dimensionality_reduction"

selection = json.loads(
    (output / "pca/selected_pca.json").read_text()
)

pca = PCA(
    n_components=selection["variance_threshold"],
    svd_solver="covariance_eigh"
)

# Reuse the tuned model parameters from the classification handover.
# Tuned parameters come from best_parameters.json.
# Fixed settings such as max_iter and random_state come from the original implementation.
# Keep the same parameters before and after dimensionality reduction for a controlled comparison.
lr = LogisticRegression(
    C=0.1, class_weight="balanced",
    max_iter=2000, random_state=42
)

dt = DecisionTreeClassifier(
    max_depth=10, min_samples_leaf=1,
    class_weight="balanced", random_state=42
)

# Five experimental configurations
experiments = [
    ("LR_Original", lr, None),
    ("LR_PCA", lr, pca),
    ("LR_LDA", lr, create_lda()),
    ("DT_Original", dt, None),
    ("DT_PCA", dt, pca)
]

comparison = output / "comparison"
comparison.mkdir(parents=True, exist_ok=True)

artifacts = ROOT / "outputs/milestone2/dimensionality_reduction/gui_artifacts"
artifacts.mkdir(parents=True, exist_ok=True)

results = []

with threadpool_limits(limits=4):

    for name, model, reducer in experiments:

        print("Running:", name, flush=True)

        pipeline = make_optimized_pipeline(
            "classification", model, reducer=reducer
        )

        # Cross-validation
        scores = cross_validate(
            pipeline, X, y,
            cv=folds,
            scoring="f1",
            error_score="raise"
        )

        # Train on full training data
        start = perf_counter()
        pipeline.fit(X, y)
        training_time = perf_counter() - start

        # Evaluate validation data
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        results.append({
            "Experiment": name,
            "Features": pipeline.named_steps["model"].n_features_in_,
            "Accuracy": accuracy_score(y_val, predictions),
            "Precision": precision_score(y_val, predictions, zero_division=0),
            "Recall": recall_score(y_val, predictions, zero_division=0),
            "F1": f1_score(y_val, predictions),
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "AveragePrecision": average_precision_score(y_val, probabilities),
            "CV_F1_Mean": scores["test_score"].mean(),
            "CV_F1_Std": scores["test_score"].std(ddof=1),
            "TrainingSeconds": training_time
        })

        # Save confusion matrix
        pd.DataFrame(
            confusion_matrix(y_val, predictions, labels=[0, 1]),
            index=["Actual_0", "Actual_1"],
            columns=["Predicted_0", "Predicted_1"]
        ).to_csv(comparison / f"{name}_confusion.csv")

        # Save validation predictions
        pd.DataFrame({
            "OriginalRowIndex": X_val.index,
            "Actual": y_val.to_numpy(),
            "Predicted": predictions,
            "Probability": probabilities
        }).to_csv(
            comparison / f"{name}_predictions.csv",
            index=False
        )

        # Save reduced pipelines
        if reducer is not None:
            path = artifacts / f"{name}.joblib"
            joblib.dump(pipeline, path, compress=3)

            loaded = joblib.load(path)
            np.testing.assert_allclose(
                probabilities[:20],
                loaded.predict_proba(X_val.iloc[:20])[:, 1]
            )

        print("Validation F1:", results[-1]["F1"], flush=True)

        pd.DataFrame(results).to_csv(
            comparison / "pca_lda_comparison.csv",
            index=False
        )

print("\nFINAL RESULTS")
print(pd.DataFrame(results).round(4).to_string(index=False))
print("\nComparison completed.")