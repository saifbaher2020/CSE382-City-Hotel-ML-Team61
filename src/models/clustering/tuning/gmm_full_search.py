"""Exploratory GMM grid: fit full training, score full training and validation.

Does not read the test split. Writes only to --output, which should be outside
the project repository. Checkpoint is saved after each of 24 configurations.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


def dense(array):
    return array.toarray() if sparse.issparse(array) else np.asarray(array)


def scores(array, labels):
    if not 1 < np.unique(labels).size < len(labels):
        return float("nan"), float("nan")
    return float(silhouette_score(array, labels)), float(davies_bouldin_score(array, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error("--output must be outside the project repository")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, V, _, _ = load_development("clustering")
    idx = np.sort(np.random.default_rng(42).choice(len(X), 2000, replace=False))
    rows = []
    with threadpool_limits(limits=4):
        for covariance in ("full", "tied", "diag", "spherical"):
            for k in range(2, 8):
                number = len(rows) + 1
                row = dict(Trial=number, Components=k, CovarianceType=covariance,
                           FitRows=len(X), TrainScoreRows=len(X),
                           ValidationScoreRows=len(V), RandomState=42,
                           NInit=5, MaxIter=200, RegCovar=1e-6)
                try:
                    model = GaussianMixture(
                        n_components=k, covariance_type=covariance,
                        init_params="kmeans", n_init=5, max_iter=200,
                        random_state=42, reg_covar=1e-6)
                    pipe = make_pipeline("clustering", model, dense=True)
                    start = perf_counter()
                    pipe.fit(X)
                    row["FitSeconds"] = perf_counter() - start
                    row["Converged"] = bool(pipe.named_steps["model"].converged_)
                    train_labels, val_labels = pipe.predict(X), pipe.predict(V)
                    prep = pipe.named_steps["preprocessor"]
                    z_train, z_val = dense(prep.transform(X)), dense(prep.transform(V))
                    row["ActualTrainClusters"] = np.unique(train_labels).size
                    row["ActualValidationClusters"] = np.unique(val_labels).size
                    row["SmallestTrainPercent"] = 100 * np.bincount(train_labels, minlength=k).min() / len(X)
                    row["SmallestValidationPercent"] = 100 * np.bincount(val_labels, minlength=k).min() / len(V)
                    row["Train2000Silhouette"], row["Train2000DBI"] = scores(z_train[idx], train_labels[idx])
                    start = perf_counter()
                    row["FullTrainSilhouette"], row["FullTrainDBI"] = scores(z_train, train_labels)
                    row["TrainScoreSeconds"] = perf_counter() - start
                    start = perf_counter()
                    row["FullValidationSilhouette"], row["FullValidationDBI"] = scores(z_val, val_labels)
                    row["ValidationScoreSeconds"] = perf_counter() - start
                    row["BICFullTrain"] = float(pipe.named_steps["model"].bic(z_train))
                    row["AICFullTrain"] = float(pipe.named_steps["model"].aic(z_train))
                except Exception as exc:
                    row["Error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / "gmm_full_grid_checkpoint.csv", index=False)
                print(f"{number:02d}/24 {covariance} K={k}: "
                      f"train={row.get('FullTrainSilhouette', float('nan')):.4f}, "
                      f"validation={row.get('FullValidationSilhouette', float('nan')):.4f}, "
                      f"converged={row.get('Converged', False)}"
                      + (f" ERROR {row['Error']}" if 'Error' in row else ""), flush=True)
    pd.DataFrame(rows).to_csv(output / "gmm_full_grid.csv", index=False)
    print(f"Saved {len(rows)} settings to {output / 'gmm_full_grid.csv'}")


if __name__ == "__main__":
    main()
