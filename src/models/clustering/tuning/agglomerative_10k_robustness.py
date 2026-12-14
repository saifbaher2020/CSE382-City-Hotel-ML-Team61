"""Ward K=3 versus K=4 on repeated larger training subsets.

Preprocessing fits on the full training split. Ward is fitted and scored on
10,000-row training subsets; it has no native validation predictor. Test is unused.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=10000)
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error("--output must be outside the project repository")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "src" / "preprocessing"))
    from modeling_pipeline import load_development, make_pipeline

    X, _, _, _, _ = load_development("clustering")
    if not 4 < args.sample_size <= len(X):
        parser.error("sample size must be between 5 and the training row count")
    prep = make_pipeline("clustering", AgglomerativeClustering(n_clusters=3)).named_steps["preprocessor"]
    with threadpool_limits(limits=4):
        z = prep.fit_transform(X)
        if sparse.issparse(z):
            z = z.toarray()
        results = []
        for seed in (42, 2027):
            idx = np.sort(np.random.default_rng(seed).choice(len(X), args.sample_size, replace=False))
            subset = z[idx]
            for k in (3, 4):
                model = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
                start = perf_counter()
                labels = model.fit_predict(subset)
                fit_seconds = perf_counter() - start
                counts = np.bincount(labels, minlength=k)
                start = perf_counter()
                sil = float(silhouette_score(subset, labels))
                score_seconds = perf_counter() - start
                dbi = float(davies_bouldin_score(subset, labels))
                row = dict(Seed=seed, SampleRows=len(idx), K=k, Linkage="ward",
                           PreprocessingFitRows=len(X), Silhouette=sil, DBI=dbi,
                           SmallestCount=int(counts.min()),
                           SmallestPercent=100 * counts.min() / len(idx),
                           LargestPercent=100 * counts.max() / len(idx),
                           ClusterCounts=counts.tolist(), FitSeconds=fit_seconds,
                           ScoreSeconds=score_seconds)
                results.append(row)
                pd.DataFrame(results).to_csv(output / "ward_10k_checkpoint.csv", index=False)
                print(f"seed={seed} Ward K={k}: silhouette={sil:.4f}, DBI={dbi:.4f}, "
                      f"smallest={counts.min()}, fit={fit_seconds:.1f}s, "
                      f"score={score_seconds:.1f}s", flush=True)
    pd.DataFrame(results).to_csv(output / "ward_10k_comparison.csv", index=False)
    print(f"Saved {len(results)} rows to {output / 'ward_10k_comparison.csv'}")


if __name__ == "__main__":
    main()
