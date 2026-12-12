
import sys
import gc
import os
import hashlib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

MODEL_PATH = (
    BASE / "robustness"
    / "robust_xgb_training"
    / "XGB_Huber_20"
    / "pipeline.joblib"
)

OUT = (
    BASE / "robustness"
    / "xgb_efficiency_benchmark"
)

OUT.mkdir(parents=True, exist_ok=True)

RF_RESULTS = (
    BASE / "robustness"
    / "rf_efficiency_benchmark"
    / "inference_benchmark.csv"
)

PROCESS = psutil.Process(os.getpid())

MB = 1024 ** 2

REPETITIONS = 10

WARMUP = 3

DEVICES = ["cpu", "cuda"]


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def memory_mb():

    return PROCESS.memory_info().rss / MB


def predict(pipeline, X):

    # Bnetaba2 bel XGBoost
    # W negative predictions beteb2a zero

    predictions = pipeline.predict(X)

    return np.maximum(
        predictions.astype(float),
        0,
    )


def benchmark(pipeline, X):

    # Warmup abl el actual measurements

    for _ in range(WARMUP):

        predict(pipeline, X)

    times = []

    for _ in range(REPETITIONS):

        start = perf_counter()

        prediction = predict(pipeline, X)

        elapsed = perf_counter() - start

        assert len(prediction) == len(X)
        assert np.isfinite(prediction).all()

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
# 3. LOAD DEVELOPMENT DATA
# ==================================================

print("=" * 70)
print("XGBOOST EFFICIENCY BENCHMARK")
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

del X, y, groups

gc.collect()

print("Validation rows:", len(V))
print("Logical CPU cores:", psutil.cpu_count())
print("Training: DISABLED")
print("Test evaluation: DISABLED")


# ==================================================
# 4. LOAD SAVED MODEL
# ==================================================

assert MODEL_PATH.is_file()

original_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

before_memory = memory_mb()

start = perf_counter()

pipeline = joblib.load(MODEL_PATH)

loading_seconds = (
    perf_counter() - start
)

gc.collect()

after_memory = memory_mb()

model = pipeline.named_steps["model"]

assert model.get_params()["objective"] == (
    "reg:pseudohubererror"
)

assert model.get_params()["huber_slope"] == 20

resources = {
    "Model": "XGB_Huber_20",

    "ModelFileSizeMiB": (
        MODEL_PATH.stat().st_size / MB
    ),

    "LoadingSeconds": loading_seconds,

    "RAMBeforeLoadingMiB": before_memory,

    "RAMAfterLoadingMiB": after_memory,

    "EstimatedLoadingRAMIncreaseMiB": (
        after_memory - before_memory
    ),
}

pd.DataFrame([resources]).to_csv(
    OUT / "model_resources.csv",
    index=False,
)

print("\nMODEL RESOURCES")

print(
    pd.DataFrame([resources])
    .round(4)
    .to_string(index=False)
)


# ==================================================
# 5. FIXED BENCHMARK INPUTS
# ==================================================

# Nafs random seed wel batch sizes beta3et RF
# 3ashan el comparison yeb2a fair

rng = np.random.default_rng(42)

positions = rng.permutation(len(V))

batches = {
    size: V.iloc[positions[:size]].copy()

    for size in [1, 100, 1000]
}

batches[len(V)] = V

results = []

accuracy_results = []

reference_predictions = None


# ==================================================
# 6. CPU AND CUDA BENCHMARK
# ==================================================

for device in DEVICES:

    print("\n" + "=" * 70)
    print("DEVICE:", device.upper())
    print("=" * 70)

    # Bne8ayar el inference device bas
    # Mesh hantrain el model tany

    model.set_params(
        device=device,
        n_jobs=8,
    )

    predictions = predict(pipeline, V)

    mae = mean_absolute_error(
        actual,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predictions,
        )
    )

    r2 = r2_score(
        actual,
        predictions,
    )

    # Bnet2aked en nafs accuracy el previous model

    assert abs(mae - 7.3440) < 0.0005

    assert (predictions >= 0).all()

    if reference_predictions is None:

        reference_predictions = (
            predictions.copy()
        )

    else:

        # CPU w GPU momken ye5talfo
        # Fe small floating-point differences

        np.testing.assert_allclose(
            predictions,
            reference_predictions,
            rtol=1e-4,
            atol=0.002,
        )

    accuracy_results.append({
        "Device": device,

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2,

        "NegativePredictions": int(
            (predictions < 0).sum()
        ),
    })

    print("Prediction verification: PASSED")

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    # El pipeline input 3al CPU
    # CUDA momken yesta5dem DMatrix fallback

    if device == "cuda":

        print(
            "CUDA-configured prediction "
            "with CPU input data"
        )

    for size, batch in batches.items():

        row = {
            "Model": "XGB_Huber_20",

            "Device": device,

            "Method": "NonNegative",
        }

        row.update(
            benchmark(
                pipeline,
                batch,
            )
        )

        results.append(row)

        print(
            f"Batch {size:5d} | "
            f"Latency "
            f"{row['MedianLatencyMs']:.4f} ms | "
            f"Throughput "
            f"{row['ThroughputPerSecond']:.2f}/s"
        )

    pd.DataFrame(results).to_csv(
        OUT / "inference_benchmark.csv",
        index=False,
    )

    pd.DataFrame(accuracy_results).to_csv(
        OUT / "accuracy_verification.csv",
        index=False,
    )


# ==================================================
# 7. COMPARE WITH RANDOM FOREST
# ==================================================

timing = pd.DataFrame(results)

accuracy = pd.DataFrame(accuracy_results)

assert len(timing) == 8

assert len(accuracy) == 2

print("\nFINAL XGBOOST BENCHMARK")

print(
    timing.round(4)
    .to_string(index=False)
)

assert RF_RESULTS.is_file()

rf = pd.read_csv(RF_RESULTS)

comparison = []

for size in batches:

    # Sequential lel small batches
    # Parallel lel large batches
    # Based on previous RF benchmark

    rf_method = (
        "Median_Sequential"
        if size <= 100
        else "Median_Parallel"
    )

    selected_rf = rf.loc[
        (rf["Model"] == "Leaf_1")
        & (rf["Method"] == rf_method)
        & (rf["BatchSize"] == size)
    ]

    assert len(selected_rf) == 1

    comparison.append({
        "Model": "Median_RF",

        "Device": "cpu",

        "BatchSize": size,

        "LatencyMs": selected_rf[
            "MedianLatencyMs"
        ].iloc[0],

        "Throughput": selected_rf[
            "ThroughputPerSecond"
        ].iloc[0],
    })

    for device in DEVICES:

        selected_xgb = timing.loc[
            (timing["Device"] == device)
            & (timing["BatchSize"] == size)
        ]

        assert len(selected_xgb) == 1

        comparison.append({
            "Model": "XGB_Huber_20",

            "Device": device,

            "BatchSize": size,

            "LatencyMs": selected_xgb[
                "MedianLatencyMs"
            ].iloc[0],

            "Throughput": selected_xgb[
                "ThroughputPerSecond"
            ].iloc[0],
        })

comparison = pd.DataFrame(comparison)

comparison["Configuration"] = (
    comparison["Model"]
    + " - "
    + comparison["Device"]
)

comparison.to_csv(
    OUT / "rf_xgb_comparison.csv",
    index=False,
)

print("\nRANDOM FOREST VS XGBOOST")

print(
    comparison.round(4)
    .to_string(index=False)
)


# ==================================================
# 8. VISUALIZATIONS
# ==================================================

for size in batches:

    selected = comparison.loc[
        comparison["BatchSize"] == size
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        selected["Configuration"],
        selected["LatencyMs"],
        color=[
            "steelblue",
            "orange",
            "seagreen",
        ],
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
    )

    ax.set_title(
        f"Prediction Latency - Batch {size}"
    )

    ax.set_ylabel("Latency (ms)")

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        OUT / f"latency_batch_{size}.png",
        dpi=200,
    )

    plt.close(fig)


# ==================================================
# 9. FINAL VERIFICATION
# ==================================================

assert hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest() == original_hash

print("\n" + "=" * 70)
print("BENCHMARK COMPLETE")
print("=" * 70)

print("Models retrained: ZERO")
print("Original saved model preserved: YES")
print("Prediction accuracy verified: YES")
print("Negative final predictions: ZERO")
print("Test evaluation performed: NO")

print("Results:", OUT)
