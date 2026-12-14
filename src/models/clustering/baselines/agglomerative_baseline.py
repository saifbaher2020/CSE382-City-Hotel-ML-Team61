"""Ward K=3 baseline, fitted and evaluated on a training sample only."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "src" / "preprocessing"))
from modeling_pipeline import load_development, make_pipeline


def main():
    output = PROJECT / "outputs/milestone2/clustering/verified_final/baselines/agglomerative"
    output.mkdir(parents=True, exist_ok=True)
    X, _, _, _, _ = load_development("clustering")
    idx = np.sort(np.random.default_rng(42).choice(len(X), 5000, replace=False))
    prep = make_pipeline("clustering", AgglomerativeClustering(n_clusters=3))
    prep = prep.named_steps["preprocessor"]
    with threadpool_limits(limits=4):
        prepared = prep.fit_transform(X)  # Preprocessing uses training rows only.
        subset = prepared[idx]
        if sparse.issparse(subset):
            subset = subset.toarray()
        model = AgglomerativeClustering(n_clusters=3, linkage="ward", metric="euclidean")
        labels = model.fit_predict(subset)
        silhouette = silhouette_score(subset, labels)
        dbi = davies_bouldin_score(subset, labels)

    pd.DataFrame([{"Algorithm": "Ward agglomerative", "K": 3,
                   "Evaluation": "training sample", "Rows": len(idx), "Seed": 42,
                   "Silhouette": silhouette, "DBI": dbi}]).to_csv(
                       output / "metrics.csv", index=False)
    pd.DataFrame({"OriginalRowIndex": X.index[idx], "Cluster": labels}).to_csv(
        output / "training_assignments.csv", index=False)
    counts = np.bincount(labels, minlength=3)
    pd.DataFrame({"Cluster": range(3), "Count": counts}).to_csv(
        output / "cluster_sizes.csv", index=False)
    profiles = X.iloc[idx].copy()
    profiles["Cluster"] = labels
    profiles.groupby("Cluster")[list(X.select_dtypes(include="number").columns)].mean().to_csv(
        output / "numerical_profiles.csv")
    artifact = {"preprocessor": prep, "model": model,
                "sample_original_indices": X.index[idx].to_numpy(),
                "native_prediction_for_new_rows": False}
    joblib.dump(artifact, output / "baseline_artifacts.joblib")
    if not np.array_equal(joblib.load(output / "baseline_artifacts.joblib")["model"].labels_, labels):
        raise RuntimeError("Saved baseline labels changed")
    print(f"Ward baseline K=3: training-sample silhouette={silhouette:.4f}, "
          f"DBI={dbi:.4f}, cluster sizes={counts.tolist()}")


if __name__ == "__main__":
    main()
