
import sys
import gc
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from joblib import Parallel, delayed

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Bnesta5dem nafs preprocessing el project

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "preprocessing"
    )
)

from optimized_pipeline import (
    ROOT,
    load_optimized_development,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

OUT = (
    BASE / "robustness"
    / "rf_efficiency_benchmark"
)

FIGURES = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Leaf_1": (
        BASE / "tuning"
        / "random_forest"
        / "rf_optuna_pipeline.joblib"
    ),

    "Leaf_2": (
        BASE / "robustness"
        / "robust_rf_training"
        / "leaf_screening"
        / "RF_Leaf_2"
        / "pipeline.joblib"
    ),
}

PROCESS = psutil.Process(os.getpid())

MB = 1024 ** 2

JOBS = 8

BATCH_SIZES = [1, 100, 1000]

REPETITIONS = 10

WARMUP = 3


# ==================================================
# 2. MEMORY MEASUREMENT
# ==================================================

def memory_mb():

    # RAM el process elly sha8al delwa2ty

    return PROCESS.memory_info().rss / MB


# ==================================================
# 3. PREDICTION METHODS
# ==================================================

def predict_mean(pipeline, X):

    # El Random Forest el asli

    return pipeline.predict(X)


def predict_median_sequential(pipeline, X):

    # Bna5od prediction kol tree
    # Wa7da wara el tanya

    prepared = pipeline.named_steps[
        "preprocessor"
    ].transform(X)

    forest = pipeline.named_steps["model"]

    predictions = np.column_stack([
        tree.predict(prepared)

        for tree in forest.estimators_
    ])

    return np.median(
        predictions,
        axis=1,
    )


def predict_median_parallel(pipeline, X):

    # Nafs el median bas el trees
    # Beteshta8al parallel 3ala 8 CPU workers

    prepared = pipeline.named_steps[
        "preprocessor"
    ].transform(X)

    forest = pipeline.named_steps["model"]

    predictions = Parallel(
        n_jobs=JOBS,
        prefer="threads",
        require="sharedmem",
    )(
        delayed(tree.predict)(prepared)

        for tree in forest.estimators_
    )

    predictions = np.column_stack(
        predictions
    )

    return np.median(
        predictions,
        axis=1,
    )


METHODS = {
    "Original_Mean": predict_mean,

    "Median_Sequential": (
        predict_median_sequential
    ),

    "Median_Parallel": (
        predict_median_parallel
    ),
}


# ==================================================
# 4. BENCHMARK FUNCTION
# ==================================================

def benchmark(function, pipeline, X):

    # Warmup 3ashan awel prediction
    # Maye2asarsh 3ala el measurements

    for _ in range(WARMUP):

        function(pipeline, X)

    times = []

    for _ in range(REPETITIONS):

        start = perf_counter()

        prediction = function(
            pipeline,
            X,
        )

        elapsed = perf_counter() - start

        assert len(prediction) == len(X)

        times.append(elapsed)

    times = np.asarray(times)

    median_seconds = np.median(times)

    return {
        "BatchSize": len(X),

        "Repetitions": REPETITIONS,

        "MeanLatencyMs": (
            times.mean() * 1000
        ),

        "MedianLatencyMs": (
            median_seconds * 1000
        ),

        "P95LatencyMs": (
            np.percentile(times, 95) * 1000
        ),

        "StdLatencyMs": (
            times.std() * 1000
        ),

        "ThroughputPerSecond": (
            len(X) / median_seconds
        ),

        "MedianMsPerBooking": (
            median_seconds * 1000 / len(X)
        ),
    }


# ==================================================
# 5. LOAD DEVELOPMENT DATA
# ==================================================

print("=" * 70)

print("RANDOM FOREST EFFICIENCY BENCHMARK")

print("=" * 70)

X, y, V, vy, groups = (
    load_optimized_development(
        "regression"
    )
)

assert len(X) == 56354

assert len(V) == 11284

assert y.eq(5400).sum() == 1

assert V.index.equals(vy.index)

actual = vy.to_numpy(dtype=float)

# Mesh me7tageen training data
# Fel benchmark, fa hanemsa7ha mn el RAM

del X, y, groups

gc.collect()

print("Validation rows:", len(V))

print("CPU logical cores:", psutil.cpu_count())

print(
    "System RAM GB:",
    round(
        psutil.virtual_memory().total
        / 1024 ** 3,
        2,
    ),
)

print("Parallel workers:", JOBS)

print("Training: DISABLED")

print("Test evaluation: DISABLED")


# ==================================================
# 6. FIXED BENCHMARK INPUTS
# ==================================================

# Bne5tar nafs el bookings lel modelen
# 3ashan el comparison yeb2a fair

rng = np.random.default_rng(42)

positions = rng.permutation(len(V))

batches = {
    size: V.iloc[positions[:size]].copy()

    for size in BATCH_SIZES
}

batches[len(V)] = V

model_results = []

accuracy_results = []

benchmark_results = []


# ==================================================
# 7. BENCHMARK BOTH MODELS
# ==================================================

for name, path in MODELS.items():

    print("\n" + "=" * 70)

    print(name)

    print("=" * 70)

    assert path.is_file(), path

    gc.collect()

    before_memory = memory_mb()

    start = perf_counter()

    pipeline = joblib.load(path)

    loading_seconds = (
        perf_counter() - start
    )

    gc.collect()

    after_memory = memory_mb()

    forest = pipeline.named_steps["model"]

    assert len(forest.estimators_) == 300

    expected_leaf = (
        1 if name == "Leaf_1" else 2
    )

    assert (
        forest.min_samples_leaf
        == expected_leaf
    )

    # Nafs CPU settings lel modelen
    # El changes di fel memory bas
    # Mesh hansave ay changes lel original models

    forest.set_params(
        n_jobs=JOBS,
        verbose=0,
    )

    nodes = sum(
        tree.tree_.node_count

        for tree in forest.estimators_
    )

    model_info = {
        "Model": name,

        "Trees": len(forest.estimators_),

        "MinSamplesLeaf": (
            forest.min_samples_leaf
        ),

        "TotalTreeNodes": nodes,

        "ModelFileSizeMB": (
            path.stat().st_size / MB
        ),

        "LoadingSeconds": loading_seconds,

        "RAMBeforeLoadingMB": before_memory,

        "RAMAfterLoadingMB": after_memory,

        "EstimatedLoadingRAMIncreaseMB": (
            after_memory - before_memory
        ),
    }

    model_results.append(model_info)

    print(
        pd.DataFrame([model_info])
        .round(4)
        .to_string(index=False)
    )

    # ==============================================
    # 8. VERIFY PREDICTION ACCURACY
    # ==============================================

    print("\nVerifying predictions...")

    mean = predict_mean(
        pipeline,
        V,
    )

    median_sequential = (
        predict_median_sequential(
            pipeline,
            V,
        )
    )

    median_parallel = (
        predict_median_parallel(
            pipeline,
            V,
        )
    )

    # Lazem sequential wel parallel
    # Yedo nafs el predictions

    np.testing.assert_allclose(
        median_sequential,
        median_parallel,
        rtol=1e-9,
        atol=1e-7,
    )

    expected_mae = (
        6.5462 if name == "Leaf_1"
        else 7.0870
    )

    assert abs(
        mean_absolute_error(
            actual,
            median_parallel,
        ) - expected_mae
    ) < 0.0002

    print(
        "Parallel median verification: PASSED"
    )

    print(
        "Previous validation accuracy: VERIFIED"
    )

    for aggregation, predicted in [
        ("Mean", mean),

        ("Median", median_parallel),
    ]:

        accuracy_results.append({
            "Model": name,

            "Aggregation": aggregation,

            "MAE": mean_absolute_error(
                actual,
                predicted,
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            ),

            "R2": r2_score(
                actual,
                predicted,
            ),
        })

    # ==============================================
    # 9. LATENCY AND THROUGHPUT
    # ==============================================

    for size, batch in batches.items():

        print(
            f"\nBatch size: {size}",
            flush=True,
        )

        for method, function in METHODS.items():

            row = {
                "Model": name,
                "Method": method,
            }

            row.update(
                benchmark(
                    function,
                    pipeline,
                    batch,
                )
            )

            benchmark_results.append(row)

            print(
                f"{method:20s} | "
                f"Latency: "
                f"{row['MedianLatencyMs']:.4f} ms | "
                f"Throughput: "
                f"{row['ThroughputPerSecond']:.2f}/s",
                flush=True,
            )

    pd.DataFrame(model_results).to_csv(
        OUT / "model_resources.csv",
        index=False,
    )

    pd.DataFrame(accuracy_results).to_csv(
        OUT / "accuracy_verification.csv",
        index=False,
    )

    pd.DataFrame(benchmark_results).to_csv(
        OUT / "inference_benchmark.csv",
        index=False,
    )

    # Bnefree el model mn el RAM
    # Abl ma ne7amel el model el tany

    del pipeline
    del forest
    del mean
    del median_sequential
    del median_parallel

    gc.collect()


# ==================================================
# 10. FINAL COMPARISON
# ==================================================

resources = pd.DataFrame(
    model_results
)

accuracy = pd.DataFrame(
    accuracy_results
)

timing = pd.DataFrame(
    benchmark_results
)

assert len(resources) == 2

assert len(accuracy) == 4

assert len(timing) == 24

print("\n" + "=" * 70)

print("MODEL RESOURCES")

print("=" * 70)

print(
    resources.round(4)
    .to_string(index=False)
)

print("\nACCURACY VERIFICATION")

print(
    accuracy.round(4)
    .to_string(index=False)
)

print("\nINFERENCE BENCHMARK")

print(
    timing.round(4)
    .to_string(index=False)
)


# ==================================================
# 11. COMPARE PARALLEL VS SEQUENTIAL
# ==================================================

speedup_results = []

for name in MODELS:

    for size in batches:

        selected = timing.loc[
            (timing["Model"] == name)
            & (timing["BatchSize"] == size)
        ]

        sequential = selected.loc[
            selected["Method"]
            == "Median_Sequential",
            "MedianLatencyMs",
        ].iloc[0]

        parallel = selected.loc[
            selected["Method"]
            == "Median_Parallel",
            "MedianLatencyMs",
        ].iloc[0]

        speedup_results.append({
            "Model": name,

            "BatchSize": size,

            "SequentialMs": sequential,

            "ParallelMs": parallel,

            "ParallelSpeedup": (
                sequential / parallel
            ),
        })

speedup = pd.DataFrame(
    speedup_results
)

speedup.to_csv(
    OUT / "parallel_speedup.csv",
    index=False,
)

print("\nPARALLEL SPEEDUP")

print(
    speedup.round(4)
    .to_string(index=False)
)


# ==================================================
# 12. CREATE VISUALIZATIONS
# ==================================================

for metric in [
    "ModelFileSizeMB",
    "LoadingSeconds",
    "TotalTreeNodes",
]:

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        resources["Model"],
        resources[metric],
        color=["steelblue", "orange"],
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.set_title(
        f"Random Forest - {metric}"
    )

    ax.set_ylabel(metric)

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# Latency comparison le kol batch size

for size in batches:

    selected = timing.loc[
        timing["BatchSize"] == size
    ]

    pivot = selected.pivot(
        index="Method",
        columns="Model",
        values="MedianLatencyMs",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5),
    )

    ax.set_title(
        f"Prediction Latency - Batch {size}"
    )

    ax.set_ylabel("Latency (ms)")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"latency_batch_{size}.png",
        dpi=200,
    )

    plt.close()


# Throughput comparison

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for name in MODELS:

    for method in METHODS:

        selected = timing.loc[
            (timing["Model"] == name)
            & (timing["Method"] == method)
        ].sort_values("BatchSize")

        ax.plot(
            selected["BatchSize"],
            selected["ThroughputPerSecond"],
            marker="o",
            label=f"{name} - {method}",
        )

ax.set_xscale("log")

ax.set_xlabel("Batch size")

ax.set_ylabel("Bookings per second")

ax.set_title("Inference Throughput")

ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    FIGURES / "throughput_comparison.png",
    dpi=200,
)

plt.close(fig)


# ==================================================
# 13. FINISH
# ==================================================

print("\n" + "=" * 70)

print("BENCHMARK COMPLETE")

print("=" * 70)

print("Models evaluated: 2")

print("Benchmark configurations: 24")

print("Median predictions verified: YES")

print("Models retrained: ZERO")

print("Saved models modified: NO")

print("Test evaluation performed: NO")

print("Results:", OUT)
