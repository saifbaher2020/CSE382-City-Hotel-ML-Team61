import sys
import gc
import hashlib
from pathlib import Path
from time import perf_counter

import joblib
import psutil
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0, str(ROOT / "src" / "preprocessing")
)

from optimized_pipeline import (
    load_optimized_development,
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE = ROOT / "outputs/milestone2/regression"

OUT = (
    BASE / "robustness"
    / "linear_efficiency_benchmark"
)

MODEL_PATH = (
    BASE / "tuning/linear_regression"
    / "linear_optuna_free_pipeline.joblib"
)

OUT.mkdir(parents=True, exist_ok=True)

FIGURES = OUT / "figures"
FIGURES.mkdir(exist_ok=True)

BATCH_SIZES = [1, 100, 1000, 11284]

REPEATS = 20
WARMUP = 3

PROCESS = psutil.Process()


def ram_mib():

    return PROCESS.memory_info().rss / 1024**2


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def main():

    print("=" * 65)
    print("LINEAR REGRESSION EFFICIENCY BENCHMARK")
    print("=" * 65)

    assert MODEL_PATH.is_file()

    original_hash = sha256(MODEL_PATH)

    # N2ees el RAM abl w ba3d loading el model

    gc.collect()

    ram_before = ram_mib()

    start = perf_counter()

    pipeline = joblib.load(MODEL_PATH)

    loading_seconds = perf_counter() - start

    ram_after = ram_mib()

    model_size = MODEL_PATH.stat().st_size / 1024**2

    resources = {
        "Model": "Linear Regression",
        "Device": "CPU",
        "ModelFileSizeMiB": model_size,
        "LoadingSeconds": loading_seconds,
        "RAMBeforeLoadingMiB": ram_before,
        "RAMAfterLoadingMiB": ram_after,
        "LoadingRAMIncreaseMiB": ram_after - ram_before,
    }

    pd.DataFrame([resources]).to_csv(
        OUT / "model_resources.csv",
        index=False,
    )

    print(f"Model size: {model_size:.6f} MiB")

    print(f"Loading time: {loading_seconds:.6f} s")

    print(
        f"Loading RAM increase: "
        f"{ram_after - ram_before:.4f} MiB"
    )

    # ==================================================
    # LOAD VALIDATION DATA
    # ==================================================

    X, y, V, vy, groups = (
        load_optimized_development("regression")
    )

    assert len(X) == 56354
    assert len(V) == 11284
    assert y.eq(5400).sum() == 1

    del X, y, groups

    gc.collect()

    def predict(frame):

        raw = pipeline.predict(frame)

        assert np.isfinite(raw).all()

        return np.maximum(raw, 0)

    # ==================================================
    # ACCURACY VERIFICATION
    # ==================================================

    predicted = predict(V)

    actual = vy.to_numpy()

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    assert abs(mae - 14.3542) < 0.0005
    assert abs(rmse - 21.0118) < 0.0005
    assert abs(r2 - 0.6882) < 0.0005

    # Net2aked en el model nafs el saved predictions

    reference = pd.read_csv(
        BASE / "tuning/linear_regression"
        / "validation_predictions.csv"
    )

    np.testing.assert_array_equal(
        V.index.to_numpy(),
        reference["OriginalRowIndex"].to_numpy(),
    )

    np.testing.assert_allclose(
        predicted,
        reference["Tuned_Linear"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    verification = {
        "Model": "Linear Regression",
        "Device": "CPU",
        "Rows": len(V),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "NegativePredictions": int(
            (predicted < 0).sum()
        ),
    }

    pd.DataFrame([verification]).to_csv(
        OUT / "accuracy_verification.csv",
        index=False,
    )

    print("\nPrediction verification: PASSED")

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    # ==================================================
    # INFERENCE BENCHMARK
    # ==================================================

    results = []
    detailed_results = []

    print("\nCPU INFERENCE BENCHMARK")

    for size in BATCH_SIZES:

        batch = V.iloc[:size].copy()

        # Warmup abl el timing

        for _ in range(WARMUP):
            predict(batch)

        timings = []

        # El timing includes preprocessing
        # Wel model prediction wel nonnegative constraint

        for repeat in range(REPEATS):

            start = perf_counter()

            prediction = predict(batch)

            elapsed = (
                perf_counter() - start
            ) * 1000

            timings.append(elapsed)

            assert len(prediction) == size

            detailed_results.append({
                "BatchSize": size,
                "Repeat": repeat + 1,
                "LatencyMs": elapsed,
            })

        timings = np.asarray(timings)

        median_ms = float(
            np.median(timings)
        )

        row = {
            "Model": "Linear Regression",
            "Device": "CPU",
            "BatchSize": size,
            "Repeats": REPEATS,
            "MedianLatencyMs": median_ms,
            "MeanLatencyMs": timings.mean(),
            "StdLatencyMs": timings.std(ddof=1),
            "P95LatencyMs": np.percentile(
                timings, 95
            ),
            "MinimumLatencyMs": timings.min(),
            "MaximumLatencyMs": timings.max(),
            "PredictionsPerSecond": (
                size * 1000 / median_ms
            ),
        }

        results.append(row)

        print(
            f"Batch {size:5d} | "
            f"Median: {median_ms:.4f} ms | "
            f"Throughput: "
            f"{row['PredictionsPerSecond']:.2f}/s"
        )

    results = pd.DataFrame(results)

    results.to_csv(
        OUT / "inference_benchmark.csv",
        index=False,
    )

    pd.DataFrame(detailed_results).to_csv(
        OUT / "individual_timings.csv",
        index=False,
    )

    # ==================================================
    # GRAPHS
    # ==================================================

    for metric in [
        "MedianLatencyMs",
        "PredictionsPerSecond",
    ]:

        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.bar(
            results["BatchSize"].astype(str),
            results[metric],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
        )

        ax.set_xlabel("Batch size")
        ax.set_ylabel(metric)

        ax.set_title(
            f"Linear Regression CPU - {metric}"
        )

        ax.margins(y=0.15)

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"{metric}.png",
            dpi=200,
        )

        plt.close(fig)

    # ==================================================
    # FINAL VERIFICATION
    # ==================================================

    assert sha256(MODEL_PATH) == original_hash

    assert len(results) == 4
    assert len(detailed_results) == 80

    print("\n" + "=" * 65)
    print("LINEAR EFFICIENCY BENCHMARK COMPLETE")
    print("=" * 65)

    print("Original model preserved: YES")
    print("Prediction verification: PASSED")
    print("Training performed: NO")
    print("Test evaluation: NO")
    print("Results:", OUT)


if __name__ == "__main__":

    with threadpool_limits(limits=4):
        main()