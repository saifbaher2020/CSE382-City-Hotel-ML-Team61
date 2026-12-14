"""MiniBatch K-Means K=3 baseline on the selected clustering features."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "src" / "preprocessing"))
from modeling_pipeline import load_development, make_pipeline


def main():
    output = PROJECT / "outputs/milestone2/clustering/verified_final/baselines/minibatch_kmeans"
    output.mkdir(parents=True, exist_ok=True)
    X, _, V, _, _ = load_development("clustering")
    model = MiniBatchKMeans(n_clusters=3, batch_size=1024, n_init=10,
                            max_iter=100, random_state=42)
    pipe = make_pipeline("clustering", model)
    with threadpool_limits(limits=4):
        pipe.fit(X)
        labels = pipe.predict(V)
        prepared = pipe.named_steps["preprocessor"].transform(V)
        scores = []
        for name, size, seed in [("screen_42", 2000, 42),
                                 ("screen_43", 2000, 43),
                                 ("screen_2026", 2000, 2026),
                                 ("verify_5000", 5000, 2027)]:
            idx = np.sort(np.random.default_rng(seed).choice(len(V), size, replace=False))
            z = prepared[idx]
            if sparse.issparse(z):
                z = z.toarray()
            scores.append({"Sample": name, "Rows": size,
                           "Silhouette": silhouette_score(z, labels[idx]),
                           "DBI": davies_bouldin_score(z, labels[idx])})

    pd.DataFrame(scores).to_csv(output / "sample_scores.csv", index=False)
    pd.DataFrame({"OriginalRowIndex": V.index, "Cluster": labels}).to_csv(
        output / "validation_assignments.csv", index=False)
    counts = np.bincount(labels, minlength=3)
    pd.DataFrame({"Cluster": range(3), "ValidationCount": counts}).to_csv(
        output / "cluster_sizes.csv", index=False)
    profiles = V.copy()
    profiles["Cluster"] = labels
    profiles.groupby("Cluster")[list(V.select_dtypes(include="number").columns)].mean().to_csv(
        output / "numerical_profiles.csv")
    joblib.dump(pipe, output / "baseline_pipeline.joblib")
    if not np.array_equal(joblib.load(output / "baseline_pipeline.joblib").predict(V), labels):
        raise RuntimeError("Saved baseline predictions changed")
    screen = [row for row in scores if row["Sample"].startswith("screen_")]
    print(f"MiniBatch K-Means baseline K=3: mean validation silhouette="
          f"{np.mean([row['Silhouette'] for row in screen]):.4f}, "
          f"mean DBI={np.mean([row['DBI'] for row in screen]):.4f}")


if __name__ == "__main__":
    main()
