
import sys
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

from threadpoolctl import threadpool_limits


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[4]

sys.path.insert(
    0,
    str(ROOT / "src" / "preprocessing")
)

from modeling_pipeline import load_development, make_pipeline


OUTPUT = (
    ROOT
    / "outputs"
    / "milestone2"
    / "clustering"
    / "tuning"
    / "gmm"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. EXPERIMENT CONFIGURATION
# ==========================================

COMPONENTS = [2, 3, 4, 5, 6, 7]

COVARIANCE_TYPES = [
    "full",
    "tied",
    "diag",
    "spherical"
]

SAMPLE_SIZE = 2000
RANDOM_STATE = 42

N_INIT = 5
MAX_ITER = 200
REG_COVAR = 1e-6


# ==========================================
# 3. LOAD EXISTING PROJECT DATA
# ==========================================

X, _, V, _, _ = load_development("clustering")

print("\n===== DATASET INFORMATION =====")

print("Training rows:", len(X))
print("Validation rows:", len(V))
print("Features:", X.shape[1])


# ==========================================
# 4. REUSE EXISTING PREPROCESSING
# ==========================================

pipeline = make_pipeline(
    "clustering",
    GaussianMixture(n_components=3)
)

preprocessor = pipeline.named_steps["preprocessor"]

with threadpool_limits(limits=4):

    start = perf_counter()

    Z_train = preprocessor.fit_transform(X)

    preprocessing_time = perf_counter() - start


# ==========================================
# 5. SELECT SAME TRAINING SAMPLE
# ==========================================

rng = np.random.default_rng(RANDOM_STATE)

sample_indices = np.sort(
    rng.choice(
        len(X),
        size=SAMPLE_SIZE,
        replace=False
    )
)

Z_sample = Z_train[sample_indices]

if sparse.issparse(Z_sample):
    Z_sample = Z_sample.toarray()
else:
    Z_sample = np.asarray(Z_sample)

if not np.isfinite(Z_sample).all():
    raise ValueError("Non-finite values found after preprocessing.")

print("\n===== SAMPLE INFORMATION =====")

print("Sample size:", len(Z_sample))
print("Prepared features:", Z_sample.shape[1])
print("Preprocessing time:", round(preprocessing_time, 4))


# ==========================================
# 6. RUN GMM CONFIGURATIONS
# ==========================================

results = []

print("\n===== GMM OPTIMIZATION =====")

total_experiments = (
    len(COMPONENTS) * len(COVARIANCE_TYPES)
)

experiment_number = 0

for covariance in COVARIANCE_TYPES:

    print(f"\n===== COVARIANCE: {covariance.upper()} =====")

    for k in COMPONENTS:

        experiment_number += 1

        print(
            f"\nExperiment {experiment_number}/{total_experiments}"
        )

        print(f"Components: {k}")

        model = GaussianMixture(
            n_components=k,
            covariance_type=covariance,
            init_params="kmeans",
            n_init=N_INIT,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            reg_covar=REG_COVAR
        )

        try:

            with threadpool_limits(limits=4):

                start = perf_counter()

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    model.fit(Z_sample)

                training_time = perf_counter() - start

            labels = model.predict(Z_sample)

            cluster_sizes = np.bincount(
                labels,
                minlength=k
            )

            actual_clusters = len(np.unique(labels))

            if actual_clusters >= 2:

                silhouette = silhouette_score(
                    Z_sample,
                    labels
                )

                dbi = davies_bouldin_score(
                    Z_sample,
                    labels
                )

            else:

                silhouette = np.nan
                dbi = np.nan

            bic = model.bic(Z_sample)
            aic = model.aic(Z_sample)

            result = {

                "Components": k,

                "CovarianceType": covariance,

                "ActualClusters": actual_clusters,

                "Silhouette": silhouette,

                "DaviesBouldin": dbi,

                "BIC": bic,

                "AIC": aic,

                "TrainingSeconds": training_time,

                "Converged": model.converged_,

                "Iterations": model.n_iter_,

                "LowerBound": model.lower_bound_,

                "SmallestCluster": int(cluster_sizes.min()),

                "LargestCluster": int(cluster_sizes.max()),

                "SmallestClusterPercent":
                    cluster_sizes.min() / SAMPLE_SIZE * 100,

                "ClusterSizes": json.dumps(
                    cluster_sizes.tolist()
                ),

                "Status": "Success"

            }

            results.append(result)

            print("Silhouette:", round(silhouette, 4))
            print("Davies-Bouldin:", round(dbi, 4))
            print("BIC:", round(bic, 2))
            print("AIC:", round(aic, 2))
            print("Training time:", round(training_time, 4))
            print("Converged:", model.converged_)
            print("Iterations:", model.n_iter_)
            print("Cluster sizes:", cluster_sizes.tolist())

        except Exception as error:

            print("EXPERIMENT FAILED:", str(error))

            results.append({

                "Components": k,

                "CovarianceType": covariance,

                "ActualClusters": np.nan,

                "Silhouette": np.nan,

                "DaviesBouldin": np.nan,

                "BIC": np.nan,

                "AIC": np.nan,

                "TrainingSeconds": np.nan,

                "Converged": False,

                "Iterations": np.nan,

                "LowerBound": np.nan,

                "SmallestCluster": np.nan,

                "LargestCluster": np.nan,

                "SmallestClusterPercent": np.nan,

                "ClusterSizes": "",

                "Status": str(error)

            })


# ==========================================
# 7. SAVE ALL EXPERIMENTS
# ==========================================

results_df = pd.DataFrame(results)

results_path = OUTPUT / "gmm_search_results.csv"

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

successful = results_df[
    results_df["Status"] == "Success"
].copy()

print("\n===== ALL GMM RESULTS =====")

if not successful.empty:

    columns = [
        "Components",
        "CovarianceType",
        "ActualClusters",
        "Silhouette",
        "DaviesBouldin",
        "BIC",
        "AIC",
        "TrainingSeconds",
        "Converged",
        "SmallestCluster"
    ]

    print(
        successful[columns]
        .round(4)
        .to_string(index=False)
    )


# ==========================================
# 9. PRELIMINARY RANKINGS
# ==========================================

valid = successful[
    (successful["ActualClusters"] >= 2)
    & (successful["ActualClusters"] <= successful["Components"])
    & (successful["Converged"] == True)
    & (successful["SmallestCluster"] > 0)
].copy()

if not valid.empty:

    print("\n===== LOWEST BIC CONFIGURATIONS =====")

    print(
        valid.sort_values("BIC")[
            ["Components", "CovarianceType", "BIC", "AIC"]
        ].head(5).round(3).to_string(index=False)
    )

    print("\n===== BEST SILHOUETTE CONFIGURATIONS =====")

    print(
        valid.sort_values(
            "Silhouette",
            ascending=False
        )[
            [
                "Components",
                "CovarianceType",
                "Silhouette",
                "DaviesBouldin",
                "SmallestCluster"
            ]
        ].head(5).round(4).to_string(index=False)
    )

else:

    print("\nWARNING: No valid converged configurations found.")


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n===== EXPERIMENT SUMMARY =====")

print("Total experiments:", total_experiments)

print("Successful:", len(successful))

print("Failed:", total_experiments - len(successful))

print("\nResults saved to:")
print(results_path)

print("\nGMM OPTIMIZATION COMPLETE")
