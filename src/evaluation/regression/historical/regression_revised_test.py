
import sys
import json
import hashlib
import gc
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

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
        Path(__file__).resolve().parents[3]
        / "preprocessing"
    )
)

from optimized_pipeline import (
    ROOT,
    prepare_features,
    load_optimized_development,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

ORIGINAL = BASE / "final_test"

OUT = BASE / "revised_test"

FIGURES = OUT / "figures"

PREDICTIONS = OUT / "predictions"

for folder in [OUT, FIGURES, PREDICTIONS]:

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

LOCK = OUT / "model_selection.json"

COMPLETE = OUT / "evaluation_complete.json"

assert not COMPLETE.exists(), (
    "Revised test evaluation already completed."
)

MODEL_PATHS = {
    "Median_RF": (
        BASE / "tuning" / "random_forest"
        / "rf_optuna_pipeline.joblib"
    ),

    "XGB_Huber_20": (
        BASE / "robustness"
        / "robust_xgb_training"
        / "XGB_Huber_20"
        / "pipeline.joblib"
    ),

    "Ridge": (
        BASE / "tuning" / "ridge"
        / "ridge_optuna_pipeline.joblib"
    ),
}

ORIGINAL_IDS = {
    "Original_RF": "rf_optuna",

    "Original_XGB": "xgb_optuna",

    "Ridge": "ridge_optuna",
}

DATA_PATH = ROOT / "data" / "H2.csv"

SPLIT_PATH = (
    ROOT / "outputs" / "splits"
    / "split_assignments.csv"
)


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


def calculate_metrics(actual, predicted):

    assert np.isfinite(predicted).all()

    error = predicted - actual

    absolute_error = np.abs(error)

    return {
        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual, predicted
            )
        ),

        "R2": r2_score(
            actual, predicted
        ),

        "Bias": error.mean(),

        "MedianAbsoluteError": (
            np.median(absolute_error)
        ),

        "P95AbsoluteError": (
            np.percentile(absolute_error, 95)
        ),

        "P99AbsoluteError": (
            np.percentile(absolute_error, 99)
        ),

        "MaximumAbsoluteError": (
            absolute_error.max()
        ),

        "MaximumPrediction": predicted.max(),

        "MinimumPrediction": predicted.min(),

        "ErrorsAbove100": int(
            (absolute_error > 100).sum()
        ),

        "ErrorsAbove500": int(
            (absolute_error > 500).sum()
        ),

        "NegativePredictions": int(
            (predicted < 0).sum()
        ),

        "Within10PctOfRows": (
            100 * np.mean(
                absolute_error <= 0.1 * np.abs(actual)
            )
        ),
    }


def predict(pipeline, X, name):

    if name == "Median_RF":

        # El trees el adeema lesa zay ma heya
        # Han8ayar aggregation bas

        prepared = pipeline.named_steps[
            "preprocessor"
        ].transform(X)

        forest = pipeline.named_steps["model"]

        assert len(forest.estimators_) == 300

        assert forest.min_samples_leaf == 1

        tree_predictions = Parallel(
            n_jobs=8,
            prefer="threads",
            require="sharedmem",
        )(
            delayed(tree.predict)(prepared)

            for tree in forest.estimators_
        )

        return np.median(
            np.column_stack(tree_predictions),
            axis=1,
        )

    if name == "XGB_Huber_20":

        # CPU inference 3ashan el application
        # W negative predicted ADR yeb2a zero

        model = pipeline.named_steps["model"]

        assert model.get_params()[
            "objective"
        ] == "reg:pseudohubererror"

        assert model.get_params()[
            "huber_slope"
        ] == 20

        model.set_params(
            device="cpu",
            n_jobs=8,
        )

        return np.maximum(
            pipeline.predict(X).astype(float),
            0.0,
        )

    return pipeline.predict(X)


# ==================================================
# 3. LOCK MODEL SELECTION BEFORE TEST EVALUATION
# ==================================================

print("=" * 70)
print("REVISED REGRESSION TEST EVALUATION")
print("=" * 70)

assert (
    ORIGINAL / "evaluation_complete.json"
).is_file()

for path in MODEL_PATHS.values():

    assert path.is_file(), path

# Bne2fel el model selection abl ma
# Ne3mel ay revised test predictions

selection = {
    "evaluation_type": (
        "Post-test robustness assessment"
    ),

    "independent_test": False,

    "primary_model": "Median_RF",

    "alternative_model": "XGB_Huber_20",

    "reference_model": "Ridge",

    "selection_metric": "Grouped CV MAE",

    "training_rows": 56354,

    "validation_rows": 11284,

    "expected_test_rows": 11261,

    "selection_evidence": {
        "Median_RF": {
            "ValidationMAE": 6.5462,
            "CV_MAE": 7.6046,
            "aggregation": "median",
        },

        "XGB_Huber_20": {
            "ValidationMAE": 7.3440,
            "CV_MAE": 8.2101,
            "objective": "reg:pseudohubererror",
            "huber_slope": 20,
            "nonnegative_prediction": True,
        },

        "Ridge": {
            "ValidationMAE": 14.3324,
            "CV_MAE": 14.5663,
        },
    },

    "model_hashes": {
        name: file_hash(path)

        for name, path in MODEL_PATHS.items()
    },

    "model_paths": {
        name: str(path.relative_to(ROOT))

        for name, path in MODEL_PATHS.items()
    },

    "data_hash": file_hash(DATA_PATH),

    "split_hash": file_hash(SPLIT_PATH),

    "evaluation_code_hash": file_hash(
        Path(__file__).resolve()
    ),

    "original_test_hashes": {
        name: file_hash(
            ORIGINAL / "predictions"
            / f"{model_id}_test_predictions.csv"
        )

        for name, model_id in ORIGINAL_IDS.items()
    },
}

if LOCK.exists():

    previous = json.loads(
        LOCK.read_text(encoding="utf-8")
    )

    assert previous == selection, (
        "Locked configuration changed."
    )

else:

    LOCK.write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )

print("Model selection: LOCKED")

print("Primary model: Median Random Forest")

print("Alternative model: XGBoost Huber 20")

print("Model training: DISABLED")


# ==================================================
# 4. VERIFY DEVELOPMENT DATA
# ==================================================

X, y, V, vy, groups = (
    load_optimized_development(
        "regression"
    )
)

assert len(X) == 56354

assert len(V) == 11284

assert X.shape[1] == 17

assert y.eq(5400).sum() == 1

assert V.index.equals(vy.index)

print("\nDevelopment data: VERIFIED")

print("ADR 5400 retained in training: YES")


# ==================================================
# 5. VERIFY SAVED MODELS ON VALIDATION
# ==================================================

# Bnet2aked en dol nafs el finalists
# Abl ay test prediction

expected_mae = {
    "Median_RF": 6.5462,

    "XGB_Huber_20": 7.3440,

    "Ridge": 14.3324,
}

validation_results = []

for name, path in MODEL_PATHS.items():

    pipeline = joblib.load(path)

    predicted = predict(
        pipeline,
        V,
        name,
    )

    metrics = calculate_metrics(
        vy.to_numpy(dtype=float),
        predicted,
    )

    assert abs(
        metrics["MAE"] - expected_mae[name]
    ) < 0.0005, name

    validation_results.append({
        "Model": name,

        **metrics,
    })

    print(
        f"{name}: VALIDATION VERIFIED | "
        f"MAE {metrics['MAE']:.4f}"
    )

    del pipeline

    gc.collect()

pd.DataFrame(validation_results).to_csv(
    OUT / "validation_verification.csv",
    index=False,
)


# ==================================================
# 6. RECOVER ORIGINAL TEST PARTITION
# ==================================================

# Bnesta5dem el original test row indices
# 3ashan nafs el bookings exactly

original_rf = pd.read_csv(
    ORIGINAL / "predictions"
    / "rf_optuna_test_predictions.csv"
)

test_indices = original_rf[
    "OriginalRowIndex"
].to_numpy(dtype=int)

assert len(test_indices) == 11261

assert len(np.unique(test_indices)) == 11261

assert set(test_indices).isdisjoint(X.index)

assert set(test_indices).isdisjoint(V.index)

raw = pd.read_csv(DATA_PATH)

assignments = pd.read_csv(SPLIT_PATH)

assert len(raw) == 79330

assert len(raw) == len(assignments)

np.testing.assert_array_equal(
    assignments["OriginalRowIndex"],
    np.arange(len(raw)),
)

test_partition = assignments.loc[
    assignments["Partition"] == "Test",
    "OriginalRowIndex",
].to_numpy(dtype=int)

assert len(test_partition) == 11333

raw_test = raw.loc[test_partition].copy()

# Nafs eligibility rules el adeema

guests = raw_test[
    ["Adults", "Children", "Babies"]
].sum(
    axis=1,
    min_count=3,
)

nights = raw_test[
    [
        "StaysInWeekendNights",
        "StaysInWeekNights",
    ]
].sum(
    axis=1,
    min_count=2,
)

eligible = ~(
    guests.eq(0) | nights.eq(0)
)

eligible_indices = raw_test.loc[
    eligible
].index

assert len(eligible_indices) == 11261

assert set(eligible_indices) == set(test_indices)

# Bnet2aked en mafish duplicate full records
# Shared between development wel test

row_hashes = pd.util.hash_pandas_object(
    raw,
    index=False,
)

test_hashes = set(
    row_hashes.loc[test_indices]
)

assert test_hashes.isdisjoint(
    row_hashes.loc[X.index]
)

assert test_hashes.isdisjoint(
    row_hashes.loc[V.index]
)

# Bne7amel Agent IDs bnafs format el training

agent = pd.read_csv(
    DATA_PATH,

    usecols=["Agent"],

    dtype=str,

    keep_default_na=False,

    na_filter=False,
)

test_raw = raw.loc[
    test_indices
].copy()

test_raw["Agent"] = agent.loc[
    test_indices,
    "Agent",
]

T = prepare_features(
    "regression",
    test_raw,
)

actual = test_raw["ADR"].to_numpy(
    dtype=float
)

assert len(T) == 11261

assert list(T.columns) == list(X.columns)

np.testing.assert_allclose(
    actual,
    original_rf["ActualADR"],
)

assert np.isfinite(actual).all()

pd.DataFrame([{
    "OriginalTestRows": len(raw_test),

    "ExcludedByOriginalRules": (
        len(raw_test) - len(T)
    ),

    "EligibleTestRows": len(T),

    "AdditionalExcludedRows": 0,

    "InputFeatures": T.shape[1],

    "FullRecordOverlap": 0,
}]).to_csv(
    OUT / "test_data_audit.csv",
    index=False,
)

print("\n" + "=" * 70)
print("TEST DATA VERIFICATION")
print("=" * 70)

print("Original test rows:", len(raw_test))

print("Original eligibility exclusions:", 72)

print("Final eligible test rows:", len(T))

print("Additional exclusions: ZERO")

print("Development/test overlap: NONE")

print("Test records: VERIFIED")

del raw, raw_test, agent
del X, y, V, vy, groups

gc.collect()


# ==================================================
# 7. LOAD ORIGINAL TEST RESULTS
# ==================================================

all_predictions = pd.DataFrame({
    "OriginalRowIndex": test_indices,

    "ActualADR": actual,
})

results = []

for name, model_id in ORIGINAL_IDS.items():

    previous = pd.read_csv(
        ORIGINAL / "predictions"
        / f"{model_id}_test_predictions.csv"
    )

    assert previous[
        "OriginalRowIndex"
    ].is_unique

    previous = previous.set_index(
        "OriginalRowIndex"
    ).loc[test_indices]

    np.testing.assert_allclose(
        previous["ActualADR"],
        actual,
    )

    predicted = previous[
        "PredictedADR"
    ].to_numpy(dtype=float)

    all_predictions[name] = predicted

    results.append({
        "Model": name,

        "Stage": "Original test",

        "TestRows": len(actual),

        **calculate_metrics(
            actual,
            predicted,
        ),
    })


# ==================================================
# 8. EVALUATE OUR REVISED MODELS
# ==================================================

print("\n" + "=" * 70)
print("REVISED MODEL TEST RESULTS")
print("=" * 70)

for name, path in MODEL_PATHS.items():

    print(f"\nEvaluating: {name}")

    pipeline = joblib.load(path)

    start = perf_counter()

    predicted = predict(
        pipeline,
        T,
        name,
    )

    inference_seconds = (
        perf_counter() - start
    )

    assert len(predicted) == 11261

    assert np.isfinite(predicted).all()

    if name in [
        "Median_RF",
        "XGB_Huber_20",
    ]:

        assert (predicted >= 0).all()

    if name == "Ridge":

        # Ridge mat8ayarsh
        # Fa lazim yedi nafs predictions el adeema

        np.testing.assert_allclose(
            predicted,

            all_predictions["Ridge"],

            rtol=1e-6,

            atol=1e-5,
        )

        print("Ridge original results: VERIFIED")

        del pipeline

        gc.collect()

        continue

    all_predictions[name] = predicted

    metrics = calculate_metrics(
        actual,
        predicted,
    )

    results.append({
        "Model": name,

        "Stage": "Revised assessment",

        "TestRows": len(actual),

        "InferenceSeconds": inference_seconds,

        **metrics,
    })

    print(f"MAE:  {metrics['MAE']:.4f}")

    print(f"RMSE: {metrics['RMSE']:.4f}")

    print(f"R2:   {metrics['R2']:.4f}")

    print(
        "Maximum absolute error:",
        round(
            metrics["MaximumAbsoluteError"],
            4,
        )
    )

    print(
        "Errors above 500:",
        metrics["ErrorsAbove500"]
    )

    pd.DataFrame({
        "OriginalRowIndex": test_indices,

        "ActualADR": actual,

        "PredictedADR": predicted,

        "Error": predicted - actual,

        "AbsoluteError": np.abs(
            predicted - actual
        ),
    }).to_csv(
        PREDICTIONS / f"{name}_test_predictions.csv",
        index=False,
    )

    del pipeline

    gc.collect()


# ==================================================
# 9. FINAL METRIC COMPARISON
# ==================================================

comparison = pd.DataFrame(results)

assert len(comparison) == 5

comparison.to_csv(
    OUT / "test_metrics.csv",
    index=False,
)

all_predictions.to_csv(
    OUT / "all_test_predictions.csv",
    index=False,
)

print("\n" + "=" * 70)
print("FINAL TEST COMPARISON")
print("=" * 70)

print(
    comparison.round(4)
    .to_string(index=False)
)

improvements = []

for old_name, new_name in [
    ("Original_RF", "Median_RF"),

    ("Original_XGB", "XGB_Huber_20"),
]:

    old = comparison.loc[
        comparison["Model"] == old_name
    ].iloc[0]

    new = comparison.loc[
        comparison["Model"] == new_name
    ].iloc[0]

    improvements.append({
        "OriginalModel": old_name,

        "RevisedModel": new_name,

        "OriginalMAE": old["MAE"],

        "RevisedMAE": new["MAE"],

        "MAEReductionPct": (
            100 * (
                old["MAE"] - new["MAE"]
            ) / old["MAE"]
        ),

        "OriginalRMSE": old["RMSE"],

        "RevisedRMSE": new["RMSE"],

        "RMSEReductionPct": (
            100 * (
                old["RMSE"] - new["RMSE"]
            ) / old["RMSE"]
        ),

        "OriginalR2": old["R2"],

        "RevisedR2": new["R2"],

        "R2Improvement": (
            new["R2"] - old["R2"]
        ),
    })

improvements = pd.DataFrame(improvements)

improvements.to_csv(
    OUT / "original_vs_revised.csv",
    index=False,
)

print("\nORIGINAL VS REVISED IMPROVEMENT")

print(
    improvements.round(4)
    .to_string(index=False)
)


# ==================================================
# 10. INVESTIGATE ORIGINAL 65 FAILED BOOKINGS
# ==================================================

# Dol el bookings elly kan el RF el asli
# Beyetnaba2lohom b 1178.71 badal 75

mask = (
    np.isclose(
        all_predictions["Original_RF"],
        1178.712227777778,

        rtol=0,

        atol=0.0001,
    )

    & np.isclose(actual, 75)
)

assert mask.sum() == 65

affected = all_predictions.loc[
    mask
].copy()

affected.to_csv(
    OUT / "original_65_affected_bookings.csv",
    index=False,
)

affected_results = []

for name in [
    "Original_RF",
    "Median_RF",
    "Original_XGB",
    "XGB_Huber_20",
    "Ridge",
]:

    predicted = affected[name].to_numpy()

    absolute_error = np.abs(
        predicted - affected["ActualADR"]
    )

    affected_results.append({
        "Model": name,

        "Rows": len(affected),

        "ActualADR": 75,

        "MeanPrediction": predicted.mean(),

        "MinimumPrediction": predicted.min(),

        "MaximumPrediction": predicted.max(),

        "MAE": absolute_error.mean(),

        "MaximumAbsoluteError": (
            absolute_error.max()
        ),
    })

affected_results = pd.DataFrame(
    affected_results
)

affected_results.to_csv(
    OUT / "affected_65_comparison.csv",
    index=False,
)

print("\n" + "=" * 70)
print("ORIGINAL 65 CATASTROPHIC BOOKINGS")
print("=" * 70)

print(
    affected_results.round(4)
    .to_string(index=False)
)


# ==================================================
# 11. PERFORMANCE BY ADR RANGE
# ==================================================

bands = [
    ("Below 50", -np.inf, 50),

    ("50-100", 50, 100),

    ("100-150", 100, 150),

    ("150-200", 150, 200),

    ("200-300", 200, 300),

    ("300+", 300, np.inf),
]

band_results = []

model_names = comparison["Model"].tolist()

for name in model_names:

    predicted = all_predictions[
        name
    ].to_numpy()

    for label, lower, upper in bands:

        band_mask = (
            (actual >= lower)
            & (actual < upper)
        )

        if not band_mask.any():

            continue

        band_results.append({
            "Model": name,

            "ADRRange": label,

            "Rows": int(band_mask.sum()),

            "MAE": mean_absolute_error(
                actual[band_mask],
                predicted[band_mask],
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual[band_mask],
                    predicted[band_mask],
                )
            ),

            "Bias": np.mean(
                predicted[band_mask]
                - actual[band_mask]
            ),
        })

band_results = pd.DataFrame(
    band_results
)

band_results.to_csv(
    OUT / "performance_by_adr_range.csv",
    index=False,
)

print("\nTEST MAE BY ADR RANGE")

print(
    band_results.pivot(
        index="ADRRange",

        columns="Model",

        values="MAE",
    ).round(4).to_string()
)


# ==================================================
# 12. SAVE LARGEST TEST ERRORS
# ==================================================

largest_errors = []

for name in model_names:

    records = pd.DataFrame({
        "Model": name,

        "OriginalRowIndex": test_indices,

        "ActualADR": actual,

        "PredictedADR": all_predictions[name],
    })

    records["AbsoluteError"] = np.abs(
        records["PredictedADR"]
        - records["ActualADR"]
    )

    largest_errors.append(
        records.nlargest(
            50,
            "AbsoluteError",
        )
    )

pd.concat(
    largest_errors,
    ignore_index=True,
).to_csv(
    OUT / "largest_test_errors.csv",
    index=False,
)


# ==================================================
# 13. GENERATE COMPARISON FIGURES
# ==================================================

colors = [
    "gray" if stage == "Original test"
    else "steelblue"

    for stage in comparison["Stage"]
]

for metric in [
    "MAE",

    "RMSE",

    "R2",

    "MaximumAbsoluteError",

    "ErrorsAbove500",

    "P95AbsoluteError",

    "Within10PctOfRows",
]:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.bar(
        comparison["Model"],
        comparison[metric],
        color=colors,
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
    )

    ax.set_title(
        f"Post-test Assessment - {metric}"
    )

    ax.set_ylabel(metric)

    ax.axhline(
        0,
        color="black",
        linewidth=0.7,
    )

    ax.margins(y=0.15)

    plt.xticks(rotation=15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric}_comparison.png",
        dpi=200,
    )

    plt.close(fig)


# Actual vs predicted

for name in [
    "Median_RF",
    "XGB_Huber_20",
]:

    predicted = all_predictions[name]

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.scatter(
        actual,
        predicted,
        s=8,
        alpha=0.3,
    )

    lower = min(
        actual.min(),
        predicted.min(),
    )

    upper = max(
        actual.max(),
        predicted.max(),
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect prediction",
    )

    ax.set_xlabel("Actual ADR")

    ax.set_ylabel("Predicted ADR")

    ax.set_title(
        f"{name} - Test Predictions"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}_actual_vs_predicted.png",
        dpi=200,
    )

    plt.close(fig)


# Comparison lel original 65 failed bookings

fig, ax = plt.subplots(
    figsize=(10, 5)
)

bars = ax.bar(
    affected_results["Model"],

    affected_results["MeanPrediction"],

    color="steelblue",
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=3,
)

ax.axhline(
    75,

    color="red",

    linestyle="--",

    label="Actual ADR = 75",
)

ax.set_title(
    "Original 65 Affected Test Bookings"
)

ax.set_ylabel("Mean predicted ADR")

ax.legend()

plt.xticks(rotation=15)

fig.tight_layout()

fig.savefig(
    FIGURES / "affected_65_predictions.png",
    dpi=200,
)

plt.close(fig)


# ADR ranges

pivot = band_results.pivot(
    index="ADRRange",

    columns="Model",

    values="MAE",
)

pivot = pivot.reindex([
    label for label, _, _ in bands
])

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6),
)

ax.set_title(
    "Test MAE by ADR Range"
)

ax.set_ylabel("MAE")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    FIGURES / "mae_by_adr_range.png",
    dpi=200,
)

plt.close()


# ==================================================
# 14. FINAL INTEGRITY VERIFICATION
# ==================================================

for name, path in MODEL_PATHS.items():

    assert file_hash(path) == (
        selection["model_hashes"][name]
    )

assert file_hash(DATA_PATH) == (
    selection["data_hash"]
)

assert file_hash(SPLIT_PATH) == (
    selection["split_hash"]
)

for name, model_id in ORIGINAL_IDS.items():

    path = (
        ORIGINAL / "predictions"
        / f"{model_id}_test_predictions.csv"
    )

    assert file_hash(path) == (
        selection["original_test_hashes"][name]
    )

assert len(all_predictions) == 11261

assert len(affected) == 65

assert len(comparison) == 5

completion = {
    "status": "COMPLETE",

    "evaluation_type": (
        "Post-test robustness assessment"
    ),

    "independent_test": False,

    "test_rows": 11261,

    "additional_test_exclusions": 0,

    "models_retrained": 0,

    "original_models_preserved": True,

    "original_test_results_preserved": True,

    "primary_model": "Median_RF",

    "alternative_model": "XGB_Huber_20",
}

COMPLETE.write_text(
    json.dumps(completion, indent=2),
    encoding="utf-8",
)

print("\n" + "=" * 70)
print("REVISED TEST EVALUATION COMPLETE")
print("=" * 70)

print("Test bookings evaluated: 11261")

print("Additional exclusions: ZERO")

print("Models retrained: ZERO")

print("Original model files preserved: YES")

print("Original test predictions preserved: YES")

print("Primary model: Median Random Forest")

print("Alternative model: XGBoost Huber 20")

print("Independent test: NO")

print("Post-test robustness assessment: YES")

print("\nResults:", OUT)
