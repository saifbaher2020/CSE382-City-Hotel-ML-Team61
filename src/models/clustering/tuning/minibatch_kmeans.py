"""One reproducible MiniBatch K-Means shortlist and final-model runner.

Run with the existing Team 61 project; never reads its test partition.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits


# One baseline and the four finalists from the previous searches.
CANDIDATES = [
    ("baseline_k3", 3, 1024, 10),
    ("k6", 6, 2048, 20),
    ("k7_1024", 7, 1024, 10),
    ("k7_2048", 7, 2048, 20),
    ("k9", 9, 2048, 20),
]
SAMPLES = [("screen_42", 2000, 42), ("screen_43", 2000, 43),
           ("screen_2026", 2000, 2026), ("verify_5000", 5000, 2027)]
FEATURES = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
            "Adults", "Children", "Babies", "Meal", "ReservedRoomType"]


def score_sample(z, labels):
    if sparse.issparse(z):
        z = z.toarray()
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    return float(silhouette_score(z, labels)), float(davies_bouldin_score(z, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select", choices=[c[0] for c in CANDIDATES],
                        help="Save this model after reviewing the comparison and cluster profiles")
    parser.add_argument("--reason", help="Short explanation for the selected model")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output.resolve()
    sys.path.insert(0, str(project / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, V, _, _ = load_development("clustering")
    if X.columns.tolist() != FEATURES or V.columns.tolist() != FEATURES:
        raise ValueError("The approved eight clustering features changed")
    output.mkdir(parents=True, exist_ok=True)
    sample_indices = {name: np.sort(np.random.default_rng(seed).choice(
        len(V), size, replace=False)) for name, size, seed in SAMPLES}
    # Save row IDs so every score can be reproduced and checked for overlap.
    pd.concat([pd.DataFrame({"Sample": name, "OriginalRowIndex": V.index[idx]})
               for name, idx in sample_indices.items()]).to_csv(
                   output / "evaluation_rows.csv", index=False)

    scores, summaries, fitted = [], [], {}
    with threadpool_limits(limits=4):
        for name, k, batch, n_init in CANDIDATES:
            params = dict(n_clusters=k, batch_size=batch, n_init=n_init,
                          max_iter=100, random_state=42)
            pipe = make_pipeline("clustering", MiniBatchKMeans(**params))
            start = perf_counter()
            pipe.fit(X)  # Includes preprocessing; training rows only.
            seconds = perf_counter() - start
            prep = pipe.named_steps["preprocessor"]
            train_labels, val_labels = pipe.predict(X), pipe.predict(V)
            train_counts = np.bincount(train_labels, minlength=k)
            val_counts = np.bincount(val_labels, minlength=k)
            z_val = prep.transform(V)
            for sample_name, idx in sample_indices.items():
                silhouette, dbi = score_sample(z_val[idx], val_labels[idx])
                scores.append(dict(Candidate=name, Sample=sample_name,
                                   Rows=len(idx), Silhouette=silhouette, DBI=dbi,
                                   SmallestSampleCluster=int(np.bincount(
                                       val_labels[idx], minlength=k).min())))
            screen = [r for r in scores if r["Candidate"] == name
                      and r["Sample"].startswith("screen_")]
            verify = next(r for r in scores if r["Candidate"] == name
                          and r["Sample"] == "verify_5000")
            summaries.append(dict(Candidate=name, K=k, BatchSize=batch,
                                  NInit=n_init, TrainingRows=len(X),
                                  ValidationRows=len(V), FitSeconds=seconds,
                                  MeanSilhouette=float(np.mean([r["Silhouette"] for r in screen])),
                                  StdSilhouette=float(np.std([r["Silhouette"] for r in screen])),
                                  MeanDBI=float(np.mean([r["DBI"] for r in screen])),
                                  Verify5000Silhouette=verify["Silhouette"],
                                  Verify5000DBI=verify["DBI"],
                                  SmallestTrainPercent=100 * train_counts.min() / len(X),
                                  SmallestValidationPercent=100 * val_counts.min() / len(V)))
            fitted[name] = (pipe, train_counts, val_counts, val_labels)
            print(f"{name}: mean silhouette={summaries[-1]['MeanSilhouette']:.4f}, "
                  f"5k={verify['Silhouette']:.4f}, "
                  f"smallest validation={summaries[-1]['SmallestValidationPercent']:.2f}%",
                  flush=True)

    score_table = pd.DataFrame(scores)
    summary = pd.DataFrame(summaries)
    score_table.to_csv(output / "sample_scores.csv", index=False)
    summary.to_csv(output / "comparison.csv", index=False)
    if not args.select:
        print("Shortlist complete. Review comparison.csv and existing candidate profiles "
              "before using --select to save a final model.")
        return
    name = args.select
    pipe, train_counts, val_counts, labels = fitted[name]
    k = pipe.named_steps["model"].n_clusters
    params = pipe.named_steps["model"].get_params()
    joblib.dump(pipe, output / "selected_pipeline.joblib")
    (output / "selected_parameters.json").write_text(json.dumps({
        "candidate": name,
        "model_parameters": {key: params[key] for key in
                             ("n_clusters", "batch_size", "n_init", "max_iter", "random_state")},
        "selection": args.reason or "Selected after reviewing scores, stability and profiles.",
        "verify_5000_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    pd.DataFrame({"OriginalRowIndex": V.index, "Cluster": labels}).to_csv(
        output / "validation_assignments.csv", index=False)
    pd.DataFrame({"Cluster": range(len(train_counts)), "TrainCount": train_counts,
                  "ValidationCount": val_counts}).to_csv(
                      output / "cluster_sizes.csv", index=False)
    profiles = V.copy()
    profiles["Cluster"] = labels
    profiles.groupby("Cluster")[FEATURES[:6]].median().to_csv(
        output / "numerical_profiles.csv")
    for column in FEATURES[6:]:
        pd.crosstab(profiles.Cluster, profiles[column], normalize="index").to_csv(
            output / f"{column}_profiles.csv")
    prep = pipe.named_steps["preprocessor"]
    z_train, z_plot = prep.transform(X), prep.transform(V.iloc[sample_indices["screen_2026"]])
    if sparse.issparse(z_train):
        z_train = z_train.toarray()
    if sparse.issparse(z_plot):
        z_plot = z_plot.toarray()
    pca = PCA(n_components=2, random_state=42).fit(z_train)
    points = pca.transform(z_plot)
    plt.figure(figsize=(7, 5))
    dots = plt.scatter(points[:, 0], points[:, 1],
                       c=labels[sample_indices["screen_2026"]],
                       cmap="tab10", vmin=-0.5, vmax=k - 0.5, s=9, alpha=0.55)
    plt.colorbar(dots, ticks=range(k), label="Cluster")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"MiniBatch K-Means: K={k}, validation sample")
    plt.tight_layout()
    plt.savefig(output / "pca_clusters.png", dpi=150)
    plt.close()
    pd.DataFrame({"Component": ["PC1", "PC2"],
                  "ExplainedVarianceRatio": pca.explained_variance_ratio_}).to_csv(
                      output / "pca_explained_variance.csv", index=False)
    # Loading must reproduce the assignments; no refit during inference.
    if not np.array_equal(joblib.load(output / "selected_pipeline.joblib").predict(V), labels):
        raise RuntimeError("Saved model predictions differ from the measured results")
    print(f"Selected {name}; verified saved predictions on {len(V)} validation rows")


if __name__ == "__main__":
    main()
