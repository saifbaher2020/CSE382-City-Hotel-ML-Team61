
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy import sparse
from threadpoolctl import threadpool_limits

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score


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
    / "agglomerative"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. EXPERIMENT CONFIGURATION
# ==========================================

SAMPLE_SIZE = 2000
RANDOM_STATE = 42

CLUSTER_COUNTS = [3, 4, 5, 6, 7]

LINKAGE_METHODS = [
    "ward",
    "average",
    "complete"
]

DISTANCE_METRIC = "euclidean"


# ==========================================
# 3. LOAD EXISTING PROJECT DATA
# ==========================================

X, _, V, _, _ = load_development("clustering")

print("\n===== DATASET INFORMATION =====")
print("Training rows:", len(X))
print("Validation rows:", len(V))
print("Original features:", X.shape[1])


# ==========================================
# 4. REUSE EXISTING PREPROCESSING
# ==========================================

pipeline = make_pipeline(
    "clustering",
    AgglomerativeClustering(n_clusters=3)
)

preprocessor = pipeline.named_steps["preprocessor"]

print("\n===== PREPROCESSING =====")

with threadpool_limits(limits=4):

    start = perf_counter()

    Z_train = preprocessor.fit_transform(X)

    preprocessing_time = perf_counter() - start


# ==========================================
# 5. SELECT THE SAME TRAINING SAMPLE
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
print("Preprocessing time:", round(preprocessing_time, 4), "seconds")


# ==========================================
# 6. RUN AGGLOMERATIVE EXPERIMENTS
# ==========================================

results = []

print("\n===== AGGLOMERATIVE OPTIMIZATION =====")

for linkage in LINKAGE_METHODS:

    print(f"\n===== LINKAGE: {linkage.upper()} =====")

    for k in CLUSTER_COUNTS:

        print(f"\nTraining K={k}, Linkage={linkage}")

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage,
            metric=DISTANCE_METRIC
        )

        with threadpool_limits(limits=4):

            start = perf_counter()

            labels = model.fit_predict(Z_sample)

            training_time = perf_counter() - start

        cluster_sizes = np.bincount(
            labels,
            minlength=k
        )

        actual_clusters = len(np.unique(labels))

        if actual_clusters < 2 or actual_clusters >= SAMPLE_SIZE:
            raise ValueError(
                f"Invalid number of clusters for K={k}, "
                f"linkage={linkage}"
            )

        silhouette = silhouette_score(
            Z_sample,
            labels
        )

        dbi = davies_bouldin_score(
            Z_sample,
            labels
        )

        smallest_cluster = int(cluster_sizes.min())
        largest_cluster = int(cluster_sizes.max())

        smallest_percentage = (
            smallest_cluster / SAMPLE_SIZE * 100
        )

        result = {
            "Algorithm": "Agglomerative Clustering",
            "Linkage": linkage,
            "Metric": DISTANCE_METRIC,
            "K": k,
            "TrainingRows": len(X),
            "SampleSize": SAMPLE_SIZE,
            "PreparedFeatures": Z_sample.shape[1],
            "ActualClusters": actual_clusters,
            "Silhouette": silhouette,
            "DaviesBouldin": dbi,
            "TrainingSeconds": training_time,
            "SmallestCluster": smallest_cluster,
            "LargestCluster": largest_cluster,
            "SmallestClusterPercent": smallest_percentage
        }

        results.append(result)

        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(dbi, 4))
        print("Training time:", round(training_time, 4), "seconds")
        print("Cluster sizes:", cluster_sizes.tolist())
        print(
            "Smallest cluster:",
            smallest_cluster,
            f"({smallest_percentage:.2f}%)"
        )


# ==========================================
# 7. RANK EXPERIMENTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "Silhouette",
        "DaviesBouldin",
        "SmallestClusterPercent"
    ],
    ascending=[False, True, False]
).reset_index(drop=True)

results_df.insert(
    0,
    "Rank",
    range(1, len(results_df) + 1)
)


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results_path = OUTPUT / "agglomerative_search_results.csv"

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 9. DISPLAY FINAL COMPARISON
# ==========================================

display_columns = [
    "Rank",
    "Linkage",
    "K",
    "Silhouette",
    "DaviesBouldin",
    "TrainingSeconds",
    "SmallestCluster",
    "SmallestClusterPercent"
]

print("\n===== FINAL AGGLOMERATIVE COMPARISON =====")

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nTotal experiments:", len(results_df))

print("\nResults saved to:")
print(results_path)

print("\nAGGLOMERATIVE OPTIMIZATION COMPLETE")
