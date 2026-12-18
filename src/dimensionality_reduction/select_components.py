import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline,
    make_cv
)

# Load training data
X, y, _, _, groups = load_optimized_development("classification")

# Verify existing CV folds
folds = list(make_cv("classification", 5).split(X, y, groups))

base = ROOT / "outputs/milestone2/classification"

saved_file = sorted(
    (base / "baselines").glob("*/cv_assignments.csv")
)[-1]

saved = pd.read_csv(saved_file).set_index("OriginalRowIndex")

for number, (train, val) in enumerate(folds, 1):
    assert set(groups[train]).isdisjoint(groups[val])
    assert (saved.loc[X.index[val], "Fold"] == number).all()

# Reuse the tuned Logistic Regression settings from the classification handover.
# C and class_weight come from best_parameters.json.
# max_iter and random_state come from the original classification implementation.
model = LogisticRegression(
    C=0.1,
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

output = ROOT / "outputs/milestone2/dimensionality_reduction/pca"

variance = pd.read_csv(output / "explained_variance.csv")
cumulative = variance["CumulativeVariance"].to_numpy()

results = []

# Test five PCA thresholds
with threadpool_limits(limits=4):

    for threshold in [0.80, 0.90, 0.95, 0.99, 0.999]:

        pca = PCA(
            n_components=threshold,
            svd_solver="covariance_eigh"
        )

        pipeline = make_optimized_pipeline(
            "classification", model, reducer=pca
        )

        scores = cross_validate(
            pipeline, X, y,
            cv=folds,
            scoring="f1",
            error_score="raise"
        )["test_score"]

        k = int(np.searchsorted(cumulative, threshold) + 1)
        sd = scores.std(ddof=1)
        se = sd / np.sqrt(len(scores))

        results.append({
            "VarianceThreshold": threshold,
            "Components": k,
            "CV_F1_Mean": scores.mean(),
            "CV_F1_Std": sd,
            "CV_F1_SE": se
        })

        print(threshold, k, scores.mean(), flush=True)

# Select using the one-standard-error rule.
# Thresholds are tested in ascending order, so the first qualifying
# configuration retains the fewest components.
df = pd.DataFrame(results)

best = df.loc[df["CV_F1_Mean"].idxmax()]
minimum = best["CV_F1_Mean"] - best["CV_F1_SE"]

selected = df[df["CV_F1_Mean"] >= minimum].iloc[0]

# Save results
df.to_csv(output / "pca_component_search.csv", index=False)

selection = {
    "variance_threshold": float(selected["VarianceThreshold"]),
    "components": int(selected["Components"]),
    "cv_f1": float(selected["CV_F1_Mean"])
}

(output / "selected_pca.json").write_text(
    json.dumps(selection, indent=2)
)

print(df.to_string(index=False))
print("Selected PCA:", selection)