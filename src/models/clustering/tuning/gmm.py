"""Reproduce the GMM baseline and shortlist using the frozen training/validation split."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


CANDIDATES = [("baseline_full_k3", 3, "full"), ("full_k2", 2, "full"),
              ("spherical_k4", 4, "spherical"), ("spherical_k7", 7, "spherical")]
SAMPLES = [("screen_42", 2000, 42), ("screen_43", 2000, 43),
           ("screen_2026", 2000, 2026), ("verify_5000", 5000, 2027)]
FEATURES = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
            "Adults", "Children", "Babies", "Meal", "ReservedRoomType"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select", choices=[item[0] for item in CANDIDATES])
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, V, _, _ = load_development("clustering")
    if X.columns.tolist() != FEATURES or V.columns.tolist() != FEATURES:
        raise ValueError("The eight approved clustering features changed")
    output.mkdir(parents=True, exist_ok=True)
    samples = {name: np.sort(np.random.default_rng(seed).choice(
        len(V), size, replace=False)) for name, size, seed in SAMPLES}
    pd.concat([pd.DataFrame({"Sample": name, "OriginalRowIndex": V.index[idx]})
               for name, idx in samples.items()]).to_csv(
                   output / "evaluation_rows.csv", index=False)

    scores, comparison = [], []
    selected = None
    with threadpool_limits(limits=4):
        for name, k, covariance in CANDIDATES:
            model = GaussianMixture(n_components=k, covariance_type=covariance,
                                    init_params="kmeans", n_init=5, max_iter=200,
                                    random_state=42, reg_covar=1e-6)
            pipe = make_pipeline("clustering", model, dense=True)
            start = perf_counter()
            pipe.fit(X)  # The preprocessor and model see training rows only.
            seconds = perf_counter() - start
            if not pipe.named_steps["model"].converged_:
                raise RuntimeError(f"{name} did not converge")
            train_labels, labels = pipe.predict(X), pipe.predict(V)
            train_counts = np.bincount(train_labels, minlength=k)
            val_counts = np.bincount(labels, minlength=k)
            z_val = np.asarray(pipe.named_steps["preprocessor"].transform(V))
            for sample_name, idx in samples.items():
                unique = np.unique(labels[idx])
                silhouette = (float(silhouette_score(z_val[idx], labels[idx]))
                              if 1 < len(unique) < len(idx) else float("nan"))
                dbi = (float(davies_bouldin_score(z_val[idx], labels[idx]))
                       if len(unique) > 1 else float("nan"))
                scores.append(dict(Configuration=name, Sample=sample_name,
                                   Rows=len(idx), Silhouette=silhouette, DBI=dbi))
            screen = [row for row in scores if row["Configuration"] == name
                      and row["Sample"].startswith("screen_")]
            verify = next(row for row in scores if row["Configuration"] == name
                          and row["Sample"] == "verify_5000")
            result = dict(Configuration=name, Components=k, CovarianceType=covariance,
                          TrainingRows=len(X), ValidationRows=len(V), FitSeconds=seconds,
                          Mean2000Silhouette=np.mean([row["Silhouette"] for row in screen]),
                          Verify5000Silhouette=verify["Silhouette"],
                          Mean2000DBI=np.mean([row["DBI"] for row in screen]),
                          Verify5000DBI=verify["DBI"],
                          MinTrainingPercent=100 * train_counts.min() / len(X),
                          MinValidationPercent=100 * val_counts.min() / len(V))
            comparison.append(result)
            print(f"{name}: silhouette={result['Mean2000Silhouette']:.4f}, "
                  f"DBI={result['Mean2000DBI']:.4f}, "
                  f"smallest validation={result['MinValidationPercent']:.2f}%", flush=True)
            if name == args.select:
                selected = (pipe, labels, train_counts, val_counts, z_val)

    pd.DataFrame(scores).to_csv(output / "sample_scores.csv", index=False)
    pd.DataFrame(comparison).to_csv(output / "comparison.csv", index=False)
    if selected is None:
        print("Comparison saved; choose a candidate after reviewing its segments.")
        return

    pipe, labels, train_counts, val_counts, z_val = selected
    k = pipe.named_steps["model"].n_components
    joblib.dump(pipe, output / "selected_pipeline.joblib")
    (output / "selected_parameters.json").write_text(json.dumps({
        "configuration": args.select, "components": k,
        "covariance_type": pipe.named_steps["model"].covariance_type,
        "n_init": 5, "max_iter": 200, "random_state": 42,
        "reason": args.reason,
        "scores_are_on_validation": True,
    }, indent=2), encoding="utf-8")
    pd.DataFrame({"OriginalRowIndex": V.index, "Cluster": labels}).to_csv(
        output / "validation_assignments.csv", index=False)
    pd.DataFrame({"Cluster": range(k), "TrainCount": train_counts,
                  "ValidationCount": val_counts}).to_csv(
                      output / "cluster_sizes.csv", index=False)
    profiles = V.copy()
    profiles["Cluster"] = labels
    profiles.groupby("Cluster")[FEATURES[:6]].mean().to_csv(
        output / "numerical_profiles.csv")
    for column in FEATURES[6:]:
        pd.crosstab(profiles.Cluster, profiles[column], normalize="index").to_csv(
            output / f"{column}_profiles.csv")
    pca = PCA(n_components=2, random_state=42).fit(
        np.asarray(pipe.named_steps["preprocessor"].transform(X)))
    idx = samples["screen_2026"]
    points = pca.transform(z_val[idx])
    plt.figure(figsize=(7, 5))
    dots = plt.scatter(points[:, 0], points[:, 1], c=labels[idx],
                       cmap="tab10", vmin=-0.5, vmax=k - 0.5, s=9, alpha=0.55)
    plt.colorbar(dots, ticks=range(k), label="Cluster")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"GMM {args.select}: validation sample")
    plt.tight_layout()
    plt.savefig(output / "pca_clusters.png", dpi=150)
    plt.close()
    pd.DataFrame({"Component": ["PC1", "PC2"],
                  "ExplainedVarianceRatio": pca.explained_variance_ratio_}).to_csv(
                      output / "pca_explained_variance.csv", index=False)
    if not np.array_equal(joblib.load(output / "selected_pipeline.joblib").predict(V), labels):
        raise RuntimeError("Saved pipeline differs from the measured validation labels")
    print(f"Selected {args.select}; verified saved predictions on {len(V)} validation rows")


if __name__ == "__main__":
    main()
