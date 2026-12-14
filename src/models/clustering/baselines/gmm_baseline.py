"""Full-covariance GMM K=3 baseline on the selected clustering features."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "src" / "preprocessing"))
from modeling_pipeline import load_development, make_pipeline


def main():
    output = PROJECT / "outputs/milestone2/clustering/verified_final/baselines/gmm"
    output.mkdir(parents=True, exist_ok=True)
    X, _, V, _, _ = load_development("clustering")
    model = GaussianMixture(n_components=3, covariance_type="full", init_params="kmeans",
                            n_init=5, max_iter=200, reg_covar=1e-6, random_state=42)
    pipe = make_pipeline("clustering", model, dense=True)
    with threadpool_limits(limits=4):
        pipe.fit(X)
        if not pipe.named_steps["model"].converged_:
            raise RuntimeError("Baseline GMM did not converge")
        labels = pipe.predict(V)
        prepared = np.asarray(pipe.named_steps["preprocessor"].transform(V))
        scores = []
        for name, size, seed in [("screen_42", 2000, 42),
                                 ("screen_43", 2000, 43),
                                 ("screen_2026", 2000, 2026),
                                 ("verify_5000", 5000, 2027)]:
            idx = np.sort(np.random.default_rng(seed).choice(len(V), size, replace=False))
            scores.append({"Sample": name, "Rows": size,
                           "Silhouette": silhouette_score(prepared[idx], labels[idx]),
                           "DBI": davies_bouldin_score(prepared[idx], labels[idx])})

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
    print(f"GMM baseline full K=3: mean validation silhouette="
          f"{np.mean([row['Silhouette'] for row in screen]):.4f}, "
          f"mean DBI={np.mean([row['DBI'] for row in screen]):.4f}")


if __name__ == "__main__":
    main()
