"""Reproduce the 54-setting MiniBatch K-Means preliminary grid search.

Run from the project root with --project-root .; scores are on a 2,000-row
training sample. Use the separate tuning script for final validation selection.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits


GRID = {"n_clusters": list(range(2, 11)), "batch_size": [512, 1024, 2048],
        "n_init": [10, 20]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project, output = args.project_root.resolve(), args.output.resolve()
    sys.path.insert(0, str(project / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, _, _, _ = load_development("clustering")
    idx = np.arange(len(X))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"OriginalRowIndex": X.index[idx]}).to_csv(
        output / "evaluation_rows.csv", index=False)

    results = []
    with threadpool_limits(limits=4):
        for trial, params in enumerate(ParameterGrid(GRID), 1):
            pipe = make_pipeline("clustering", MiniBatchKMeans(
                **params, max_iter=100, random_state=42))
            start = perf_counter()
            pipe.fit(X)
            seconds = perf_counter() - start
            labels = pipe.predict(X)
            z = pipe.named_steps["preprocessor"].transform(X.iloc[idx])
            if sparse.issparse(z):
                z = z.toarray()
            sample_labels = labels[idx]
            valid = len(np.unique(sample_labels)) > 1
            counts = np.bincount(labels, minlength=params["n_clusters"])
            results.append({"Trial": trial, "K": params["n_clusters"],
                            "BatchSize": params["batch_size"], "NInit": params["n_init"],
                            "MaxIter": 100, "RandomState": 42,
                            "TrainingRows": len(X), "EvaluationRows": len(idx),
                            "EvaluationPopulation": "full training split",
                            "Silhouette": silhouette_score(z, sample_labels) if valid else np.nan,
                            "DBI": davies_bouldin_score(z, sample_labels) if valid else np.nan,
                            "SmallestTrainingCluster": int(counts.min()),
                            "LargestTrainingPercent": 100 * counts.max() / len(X),
                            "FitSeconds": seconds})
            pd.DataFrame(results).to_csv(output / 'full_grid_checkpoint.csv', index=False)
            print(f"{trial:02d}/54 K={params['n_clusters']}, "
                  f"batch={params['batch_size']}, n_init={params['n_init']}", flush=True)

    pd.DataFrame(results).to_csv(output / "full_grid_reproduced.csv", index=False)
    print("Search saved. Select a final model using repeated validation samples, "
          "not these in-sample scores.")


if __name__ == "__main__":
    main()
