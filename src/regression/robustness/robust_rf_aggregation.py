
import sys
import hashlib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Bne7aded makan el preprocessing files

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "preprocessing")
)

from optimized_pipeline import (
    ROOT,
    load_optimized_development,
)


# ==================================================
# 1. PATHS
# ==================================================

MODEL_PATH = (
    ROOT / "outputs" / "milestone2"
    / "regression" / "tuning"
    / "random_forest"
    / "rf_optuna_pipeline.joblib"
)

OUT = (
    ROOT / "outputs" / "milestone2"
    / "regression" / "robustness"
    / "aggregation"
)

FIGURES = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


# ==================================================
# 2. LOAD ORIGINAL DATA AND MODEL
# ==================================================

print("=" * 65)
print("ROBUST RANDOM FOREST AGGREGATION")
print("=" * 65)

# Bne7amel nafs el data elly esta5damnaha abl keda

X, y, V, vy, groups = load_optimized_development(
    "regression"
)

assert len(X) == 56354
assert len(V) == 11284

assert X.index.equals(y.index)
assert V.index.equals(vy.index)

assert y.eq(5400).sum() == 1

assert X.shape[1] == 17
assert V.shape[1] == 17

assert not set(X.index).intersection(V.index)

assert MODEL_PATH.is_file(), MODEL_PATH

original_hash = file_hash(MODEL_PATH)

pipeline = joblib.load(MODEL_PATH)

forest = pipeline.named_steps["model"]

assert isinstance(forest, RandomForestRegressor)
assert len(forest.estimators_) == 300

assert list(pipeline.named_steps) == [
    "preprocessor", "model"
]

print("Training records:", len(X))
print("Validation records:", len(V))
print("Input features:", X.shape[1])
print("Number of trees:", len(forest.estimators_))
print("ADR 5400: RETAINED")
print("Model training: DISABLED")
print("Test evaluation: DISABLED")


# ==================================================
# 3. ORIGINAL RANDOM FOREST PREDICTIONS
# ==================================================

# Hena bnesta5dem el model el asli zay ma howa

start = perf_counter()

original_predictions = pipeline.predict(V)

original_seconds = perf_counter() - start

actual = vy.to_numpy(dtype=float)

original_mae = mean_absolute_error(
    actual, original_predictions
)

# Bnet2aked en da nafs el model elly e5tarnah abl keda

assert abs(original_mae - 8.0219675) < 0.0002

print("\nOriginal model verification: PASSED")
print("Original validation MAE:", original_mae)


# ==================================================
# 4. EXTRACT INDIVIDUAL TREE PREDICTIONS
# ==================================================

# Badal ma na5od el final prediction bas
# Hana5od prediction kol tree lwa7daha

start = perf_counter()

prepared = pipeline.named_steps[
    "preprocessor"
].transform(V)

# Kol row booking
# Kol column prediction mn tree wa7da

tree_predictions = np.empty(
    (len(V), len(forest.estimators_)),
    dtype=np.float64,
)

for i, tree in enumerate(forest.estimators_):

    tree_predictions[:, i] = tree.predict(prepared)

    if (i + 1) % 50 == 0:

        print(
            f"Extracted predictions: {i + 1}/300 trees",
            flush=True,
        )

extraction_seconds = perf_counter() - start

assert tree_predictions.shape == (11284, 300)

assert np.isfinite(tree_predictions).all()

print("\nTree prediction matrix:", tree_predictions.shape)


# ==================================================
# 5. AGGREGATION FUNCTIONS
# ==================================================

def mean_aggregation(values):

    return np.mean(values, axis=1)


def median_aggregation(values):

    # Bna5od el middle value badal el average

    return np.median(values, axis=1)


def trimmed_mean(values, fraction):

    # Bnerateb predictions el trees
    # W bansheel percentage mn el tarafen
    # El training data mesh betet8ayar

    ordered = np.sort(values, axis=1)

    k = int(values.shape[1] * fraction)

    return ordered[:, k:-k].mean(axis=1)


def winsorized_mean(values, fraction):

    # Bn7aded lower w upper limits
    # Mn predictions el trees nafsaha
    # Mesh mn el ADR training data

    ordered = np.sort(values, axis=1)

    k = int(values.shape[1] * fraction)

    lower = ordered[:, k:k + 1]

    upper = ordered[:, -k - 1:-k]

    clipped = np.clip(values, lower, upper)

    return clipped.mean(axis=1)


# ==================================================
# 6. COMPARE AGGREGATION METHODS
# ==================================================

methods = {
    "Original_Mean": mean_aggregation,

    "Median": median_aggregation,

    "Trimmed_Mean_10": (
        lambda values: trimmed_mean(values, 0.10)
    ),

    "Trimmed_Mean_20": (
        lambda values: trimmed_mean(values, 0.20)
    ),

    "Winsorized_Mean_10": (
        lambda values: winsorized_mean(values, 0.10)
    ),
}

results = []

predictions = pd.DataFrame({
    "OriginalRowIndex": V.index,
    "ActualADR": actual,
})

print("\n" + "=" * 65)
print("AGGREGATION COMPARISON")
print("=" * 65)

for name, function in methods.items():

    start = perf_counter()

    pred = function(tree_predictions)

    aggregation_seconds = perf_counter() - start

    assert np.isfinite(pred).all()

    if name == "Original_Mean":

        # Lazem el mean beta3na yedeena
        # nafs prediction el Random Forest el asli

        np.testing.assert_allclose(
            pred,
            original_predictions,
            rtol=1e-9,
            atol=1e-7,
        )

        print("Original mean reconstruction: PASSED")

    error = pred - actual

    absolute_error = np.abs(error)

    predictions[name] = pred

    results.append({
        "Method": name,

        "ValidationRows": len(actual),

        "MAE": mean_absolute_error(actual, pred),

        "RMSE": np.sqrt(
            mean_squared_error(actual, pred)
        ),

        "R2": r2_score(actual, pred),

        "Bias": np.mean(error),

        "MedianAbsoluteError": np.median(
            absolute_error
        ),

        "P95AbsoluteError": np.percentile(
            absolute_error, 95
        ),

        "P99AbsoluteError": np.percentile(
            absolute_error, 99
        ),

        "MaximumAbsoluteError": absolute_error.max(),

        "MaximumPrediction": pred.max(),

        "ErrorsAbove100": int(
            (absolute_error > 100).sum()
        ),

        "ErrorsAbove500": int(
            (absolute_error > 500).sum()
        ),

        "NegativePredictions": int(
            (pred < 0).sum()
        ),

        "AggregationSeconds": aggregation_seconds,

        "SharedExtractionSeconds": extraction_seconds,

        "EstimatedSequentialInferenceSeconds": (
            extraction_seconds + aggregation_seconds
        ),
    })

    print(
        f"{name:22s} | "
        f"MAE: {results[-1]['MAE']:.4f} | "
        f"RMSE: {results[-1]['RMSE']:.4f} | "
        f"R2: {results[-1]['R2']:.4f}"
    )

comparison = pd.DataFrame(results)

comparison["MAEImprovementPct"] = (
    100 * (original_mae - comparison["MAE"])
    / original_mae
)

comparison.to_csv(
    OUT / "comparison.csv",
    index=False,
)

predictions.to_csv(
    OUT / "validation_predictions.csv",
    index=False,
)

print("\nFULL RESULTS")

print(comparison.round(4).to_string(index=False))


# ==================================================
# 7. PERFORMANCE BY ADR RANGE
# ==================================================

# Mesh 3ayzeen ne7asen el overall error
# W ne5asar accuracy fel expensive bookings

bands = [
    ("Below 50", -np.inf, 50),
    ("50-100", 50, 100),
    ("100-150", 100, 150),
    ("150-200", 150, 200),
    ("200-300", 200, 300),
    ("300+", 300, np.inf),
]

band_results = []

for name in methods:

    pred = predictions[name].to_numpy()

    for label, lower, upper in bands:

        mask = (
            (actual >= lower)
            & (actual < upper)
        )

        if not mask.any():
            continue

        band_results.append({
            "Method": name,
            "ADRRange": label,
            "Rows": int(mask.sum()),

            "MAE": mean_absolute_error(
                actual[mask], pred[mask]
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual[mask], pred[mask]
                )
            ),

            "Bias": np.mean(
                pred[mask] - actual[mask]
            ),
        })

band_results = pd.DataFrame(band_results)

band_results.to_csv(
    OUT / "performance_by_adr_range.csv",
    index=False,
)

print("\nMAE BY ADR RANGE")

print(
    band_results.pivot(
        index="ADRRange",
        columns="Method",
        values="MAE",
    ).round(4).to_string()
)


# ==================================================
# 8. EXTREME TREE PREDICTIONS
# ==================================================

# Bneshoof kam tree betetnaba2 b ADR 5400
# Lel validation bookings

extreme_counts = np.isclose(
    tree_predictions,
    5400,
    rtol=0,
    atol=1e-8,
).sum(axis=1)

diagnostics = predictions.copy()

diagnostics["TreesPredicting5400"] = extreme_counts

diagnostics["MaximumTreePrediction"] = (
    tree_predictions.max(axis=1)
)

diagnostics["MinimumTreePrediction"] = (
    tree_predictions.min(axis=1)
)

diagnostics = diagnostics.sort_values(
    ["TreesPredicting5400", "MaximumTreePrediction"],
    ascending=False,
)

diagnostics.to_csv(
    OUT / "extreme_tree_diagnostics.csv",
    index=False,
)

print("\nEXTREME TREE ANALYSIS")

print(
    "Validation rows with at least one tree predicting 5400:",
    int((extreme_counts > 0).sum())
)

print(
    "Maximum number of trees predicting 5400:",
    int(extreme_counts.max())
)

print("\nTOP 10 VALIDATION DIAGNOSTIC RECORDS")

print(
    diagnostics.head(10)
    .round(4)
    .to_string(index=False)
)


# ==================================================
# 9. VISUALIZATIONS
# ==================================================

# Bnersem comparison lel metrics el mohema

for metric in [
    "MAE",
    "RMSE",
    "R2",
    "MaximumAbsoluteError",
    "P99AbsoluteError",
]:

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        comparison["Method"],
        comparison[metric],
        color=["gray"] + ["steelblue"] * 4,
    )

    ax.bar_label(bars, fmt="%.4f", padding=3)

    ax.set_title(f"Validation {metric} Comparison")
    ax.set_ylabel(metric)

    ax.tick_params(axis="x", rotation=20)

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric.lower()}_comparison.png",
        dpi=200,
    )

    plt.close(fig)


# Comparison fel ADR ranges

pivot = band_results.pivot(
    index="ADRRange",
    columns="Method",
    values="MAE",
)

pivot = pivot.reindex(
    [band[0] for band in bands]
)

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6),
)

ax.set_title("MAE by Actual ADR Range")
ax.set_xlabel("ADR range")
ax.set_ylabel("MAE")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES / "mae_by_adr_range.png",
    dpi=200,
)

plt.close()


# ==================================================
# 10. FINAL VERIFICATION
# ==================================================

assert file_hash(MODEL_PATH) == original_hash

assert len(X) == 56354
assert y.eq(5400).sum() == 1

assert len(predictions) == 11284

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETE")
print("=" * 65)

print("Original model integrity: VERIFIED")
print("Original mean predictions: VERIFIED")
print("Training data preserved: YES")
print("ADR 5400 retained: YES")
print("Models retrained: ZERO")
print("Test evaluation performed: NO")

print(
    "Original pipeline inference seconds:",
    round(original_seconds, 4)
)

print(
    "Shared tree extraction seconds:",
    round(extraction_seconds, 4)
)

print("\nResults saved to:", OUT)
