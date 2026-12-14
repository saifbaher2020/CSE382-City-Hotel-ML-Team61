"""Check shortlisted Agglomerative settings on repeated training subsets.

Unlike K-Means and GMM, Agglomerative has no native prediction on validation.
All scores here are in-sample and must be labelled that way in the report.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits


CANDIDATES = [("ward_k3", "ward", 3), ("ward_k4", "ward", 4),
              ("ward_k6", "ward", 6), ("complete_k3", "complete", 3),
              ("average_k3", "average", 3)]
SAMPLES = [("repeat_42", 2000, 42), ("repeat_43", 2000, 43),
           ("repeat_2026", 2000, 2026),
           ("verify_5000_42", 5000, 42),
           ("verify_5000_43", 5000, 43),
           ("verify_5000_2027", 5000, 2027)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, V, _, _ = load_development("clustering")
    output.mkdir(parents=True, exist_ok=True)
    prep = make_pipeline("clustering", AgglomerativeClustering(n_clusters=3))
    prep = prep.named_steps["preprocessor"]
    with threadpool_limits(limits=4):
        z = prep.fit_transform(X)  # Full training only; validation and test stay out.
        if sparse.issparse(z):
            z = z.toarray()
        samples = {name: np.sort(np.random.default_rng(seed).choice(
            len(X), size, replace=False)) for name, size, seed in SAMPLES}
        pd.concat([pd.DataFrame({"Sample": name, "OriginalRowIndex": X.index[idx]})
                   for name, idx in samples.items()]).to_csv(output / "training_sample_rows.csv",
                                                              index=False)
        results = []
        for sample_name, idx in samples.items():
            subset = z[idx]
            for name, linkage, k in CANDIDATES:
                model = AgglomerativeClustering(n_clusters=k, linkage=linkage,
                                                metric="euclidean", compute_distances=True)
                start = perf_counter()
                labels = model.fit_predict(subset)
                seconds = perf_counter() - start
                counts = np.bincount(labels, minlength=k)
                result = dict(Candidate=name, Sample=sample_name, FitRows=len(idx),
                              FitSeconds=seconds,
                              Silhouette=float(silhouette_score(subset, labels)),
                              DBI=float(davies_bouldin_score(subset, labels)),
                              SmallestCount=int(counts.min()),
                              LargestPercent=100 * counts.max() / len(idx),
                              ClusterCounts=counts.tolist())
                results.append(result)
                print(f"{sample_name} {name}: silhouette={result['Silhouette']:.4f}, "
                      f"smallest={counts.min()}, largest={result['LargestPercent']:.1f}%",
                      flush=True)
                if sample_name == "repeat_42" and name == "complete_k3":
                    rare = X.iloc[idx].copy()
                    rare["Cluster"] = labels
                    rare["OriginalRowIndex"] = X.index[idx]
                    rare.loc[rare.Cluster.isin(np.flatnonzero(counts <= 20))].to_csv(
                        output / "complete_k3_rare_rows.csv", index=False)
                if sample_name == "verify_5000_43" and name == "ward_k3":
                    rare = X.iloc[idx].copy()
                    rare["Cluster"] = labels
                    rare["OriginalRowIndex"] = X.index[idx]
                    rare.loc[rare.Cluster.isin(np.flatnonzero(counts <= 3))].to_csv(
                        output / "ward_k3_singleton_rows.csv", index=False)
                if sample_name == "verify_5000_42" and name in ("ward_k3", "ward_k4"):
                    candidate_dir = output / "final_candidates" / name
                    candidate_dir.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame({"OriginalRowIndex": X.index[idx], "Cluster": labels}).to_csv(
                        candidate_dir / "training_assignments.csv", index=False)
                    pd.DataFrame({"Cluster": range(k), "Count": counts,
                                  "Percentage": counts / len(idx) * 100}).to_csv(
                                      candidate_dir / "cluster_sizes.csv", index=False)
                    profiles = X.iloc[idx].copy()
                    profiles["Cluster"] = labels
                    profiles.groupby("Cluster")[list(X.columns[:6])].mean().to_csv(
                        candidate_dir / "numerical_profiles.csv")
                    for column in ("Meal", "ReservedRoomType"):
                        pd.crosstab(profiles.Cluster, profiles[column],
                                    normalize="index").to_csv(
                                        candidate_dir / f"{column}_profiles.csv")
                    artifact = {"preprocessor": prep, "model": model,
                                "sample_original_indices": X.index[idx].to_numpy(),
                                "features": X.columns.tolist(),
                                "native_prediction_for_new_rows": False}
                    joblib.dump(artifact, candidate_dir / "artifacts.joblib")
                    saved = joblib.load(candidate_dir / "artifacts.joblib")
                    if not np.array_equal(saved["model"].labels_, labels):
                        raise RuntimeError("Saved Agglomerative labels differ")
                    pca = PCA(n_components=2, random_state=42).fit(z)
                    points = pca.transform(subset)
                    plt.figure(figsize=(7, 5))
                    dots = plt.scatter(points[:, 0], points[:, 1], c=labels,
                                       cmap="tab10", vmin=-0.5, vmax=k - 0.5,
                                       s=7, alpha=0.5)
                    plt.colorbar(dots, ticks=range(k), label="Cluster")
                    plt.title(f"Ward K={k}: 5,000 training rows, seed 42")
                    plt.xlabel("PC1")
                    plt.ylabel("PC2")
                    plt.tight_layout()
                    plt.savefig(candidate_dir / "pca_clusters.png", dpi=150)
                    plt.close()
                    print(f"Saved and verified {name} artifacts on the seed-42 sample",
                          flush=True)
                if sample_name == "verify_5000_2027" and name == "ward_k3":
                    pd.DataFrame({"OriginalRowIndex": X.index[idx], "Cluster": labels}).to_csv(
                        output / "ward_k3_assignments_5000.csv", index=False)
                    profiles = X.iloc[idx].copy()
                    profiles["Cluster"] = labels
                    profiles.groupby("Cluster")[list(X.columns[:6])].median().to_csv(
                        output / "ward_k3_numerical_profiles.csv")
                    # Show only the last 25 merges of the 5,000-row hierarchy.
                    child_counts = np.zeros(len(model.children_))
                    for i, children in enumerate(model.children_):
                        child_counts[i] = sum(1 if c < len(idx) else
                                              child_counts[c - len(idx)] for c in children)
                    link_matrix = np.column_stack((model.children_, model.distances_, child_counts))
                    plt.figure(figsize=(9, 5))
                    dendrogram(link_matrix, truncate_mode="lastp", p=25, no_labels=True)
                    plt.title("Ward hierarchy: last 25 merges (5,000 training rows)")
                    plt.ylabel("Merge distance")
                    plt.tight_layout()
                    plt.savefig(output / "ward_k3_dendrogram.png", dpi=150)
                    plt.close()
                    pca = PCA(n_components=2, random_state=42).fit(z)
                    points = pca.transform(subset)
                    plt.figure(figsize=(7, 5))
                    dots = plt.scatter(points[:, 0], points[:, 1], c=labels,
                                       cmap="tab10", vmin=-0.5, vmax=k - 0.5,
                                       s=7, alpha=0.5)
                    plt.colorbar(dots, ticks=range(k), label="Cluster")
                    plt.title("Ward K=3: 5,000 training rows")
                    plt.xlabel("PC1")
                    plt.ylabel("PC2")
                    plt.tight_layout()
                    plt.savefig(output / "ward_k3_pca.png", dpi=150)
                    plt.close()

    pd.DataFrame(results).to_csv(output / "sample_scores.csv", index=False)
    summaries = []
    for name, _, _ in CANDIDATES:
        records = [r for r in results if r["Candidate"] == name]
        repeat = [r for r in records if r["Sample"].startswith("repeat_")]
        verify = [r for r in records if r["Sample"].startswith("verify_5000")]
        summaries.append(dict(Candidate=name,
                              Mean2000Silhouette=np.mean([r["Silhouette"] for r in repeat]),
                              Min2000Silhouette=min(r["Silhouette"] for r in repeat),
                              Mean5000Silhouette=np.mean([r["Silhouette"] for r in verify]),
                              Min5000Silhouette=min(r["Silhouette"] for r in verify),
                              Max5000LargestPercent=max(r["LargestPercent"] for r in verify),
                              Min5000SmallestCount=min(r["SmallestCount"] for r in verify)))
    pd.DataFrame(summaries).to_csv(output / "comparison.csv", index=False)
    print("Agglomerative verification complete; scores are training-subset scores.")


if __name__ == "__main__":
    main()
