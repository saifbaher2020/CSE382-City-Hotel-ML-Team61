
import sys
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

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
    make_optimized_pipeline,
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
    / "robust_xgb_training"
)

FIGURES = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

FIGURES.mkdir(parents=True, exist_ok=True)

# El original models elly trained abl keda

EXISTING_MODELS = {
    "XGB_Original_Tuned": (
        BASE / "tuning" / "xgboost"
        / "xgb_optuna_pipeline.joblib"
    ),

    "XGB_Original_Log": (
        BASE / "baselines" / "xgboost"
        / "xgb_log_pipeline.joblib"
    ),
}

# El loss functions el gedida

CONFIGURATIONS = [
    {
        "Name": "XGB_Absolute",
        "Objective": "reg:absoluteerror",
        "HuberSlope": None,
    },
    {
        "Name": "XGB_Huber_10",
        "Objective": "reg:pseudohubererror",
        "HuberSlope": 10,
    },
    {
        "Name": "XGB_Huber_20",
        "Objective": "reg:pseudohubererror",
        "HuberSlope": 20,
    },
    {
        "Name": "XGB_Huber_50",
        "Objective": "reg:pseudohubererror",
        "HuberSlope": 50,
    },
]


# ==================================================
# 2. METRICS
# ==================================================

def calculate_metrics(actual, predicted):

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

        "MedianAbsoluteError": np.median(
            absolute_error
        ),

        "P95AbsoluteError": np.percentile(
            absolute_error, 95
        ),

        "P99AbsoluteError": np.percentile(
            absolute_error, 99
        ),

        "MaximumAbsoluteError": (
            absolute_error.max()
        ),

        "MaximumPrediction": predicted.max(),

        "ErrorsAbove100": int(
            (absolute_error > 100).sum()
        ),

        "ErrorsAbove500": int(
            (absolute_error > 500).sum()
        ),

        "NegativePredictions": int(
            (predicted < 0).sum()
        ),
    }


# ==================================================
# 3. LOAD ORIGINAL DEVELOPMENT DATA
# ==================================================

print("=" * 70)
print("ROBUST XGBOOST TRAINING")
print("=" * 70)

X, y, V, vy, groups = (
    load_optimized_development(
        "regression"
    )
)

assert len(X) == 56354

assert len(V) == 11284

assert X.shape[1] == 17

assert X.index.equals(y.index)

assert V.index.equals(vy.index)

assert y.eq(5400).sum() == 1

assert not set(X.index).intersection(V.index)

actual = vy.to_numpy(dtype=float)

print("XGBoost version:", xgb.__version__)

print("Training rows:", len(X))

print("Validation rows:", len(V))

print("Input features:", X.shape[1])

print("Requested training device: CUDA")

print("ADR 5400: RETAINED")

print("Target exclusion: DISABLED")

print("Target capping: DISABLED")

print("Test evaluation: DISABLED")

print("New models to train: 4")


# ==================================================
# 4. LOAD ORIGINAL TUNED PARAMETERS
# ==================================================

# Bna5od el original tuned hyperparameters
# Mn el model elly already saved

assert EXISTING_MODELS[
    "XGB_Original_Tuned"
].is_file()

original_pipeline = joblib.load(
    EXISTING_MODELS["XGB_Original_Tuned"]
)

original_model = original_pipeline.named_steps[
    "model"
]

assert isinstance(
    original_model,
    xgb.XGBRegressor,
)

original_params = original_model.get_params()

assert original_params["objective"] == (
    "reg:squarederror"
)

parameter_names = [
    "n_estimators",
    "max_depth",
    "learning_rate",
    "subsample",
    "colsample_bytree",
    "min_child_weight",
    "gamma",
    "reg_alpha",
    "reg_lambda",
]

COMMON_PARAMS = {
    key: original_params[key]

    for key in parameter_names
}

COMMON_PARAMS.update({
    "tree_method": "hist",

    "device": "cuda",

    "random_state": 42,

    "n_jobs": 8,

    "verbosity": 1,

    # Starting prediction based on training data
    # 3ashan Huber mayebda2sh b value ba3eeda

    "base_score": float(y.median()),
})

print("\nCOMMON TRAINING PARAMETERS")

for key, value in COMMON_PARAMS.items():

    print(f"{key}: {value}")

del original_pipeline
del original_model


# ==================================================
# 5. EVALUATION FUNCTION
# ==================================================

results = []

band_results = []

bands = [
    ("Below 50", -np.inf, 50),

    ("50-100", 50, 100),

    ("100-150", 100, 150),

    ("150-200", 150, 200),

    ("200-300", 200, 300),

    ("300+", 300, np.inf),
]


def evaluate(
    name,
    pipeline,
    objective,
    huber_slope,
    training_seconds,
    model_path,
    existing,
):

    # Bne2ees el predictions 3ala validation bas

    start = perf_counter()

    predicted = pipeline.predict(V)

    prediction_seconds = (
        perf_counter() - start
    )

    assert len(predicted) == len(actual)

    assert np.isfinite(predicted).all()

    folder = OUT / name

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    row = {
        "Model": name,

        "Objective": objective,

        "HuberSlope": huber_slope,

        "ExistingModel": existing,

        "TrainingRows": len(X),

        "ValidationRows": len(V),

        "TrainingSeconds": training_seconds,

        "PredictionSeconds": prediction_seconds,

        "ModelSizeMiB": (
            model_path.stat().st_size
            / 1024 ** 2
        ),
    }

    row.update(
        calculate_metrics(
            actual,
            predicted,
        )
    )

    results.append(row)

    # Save predictions lel comparison

    pd.DataFrame({
        "OriginalRowIndex": V.index,

        "ActualADR": actual,

        "PredictedADR": predicted,

        "Error": predicted - actual,

        "AbsoluteError": np.abs(
            predicted - actual
        ),
    }).to_csv(
        folder / "validation_predictions.csv",
        index=False,
    )

    # Bne2ees el performance fel different ADR ranges

    for label, lower, upper in bands:

        mask = (
            (actual >= lower)
            & (actual < upper)
        )

        if not mask.any():
            continue

        band_results.append({
            "Model": name,

            "ADRRange": label,

            "Rows": int(mask.sum()),

            "MAE": mean_absolute_error(
                actual[mask],
                predicted[mask],
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual[mask],
                    predicted[mask],
                )
            ),

            "Bias": np.mean(
                predicted[mask] - actual[mask]
            ),
        })

    pd.DataFrame(results).to_csv(
        OUT / "comparison.csv",
        index=False,
    )

    pd.DataFrame(band_results).to_csv(
        OUT / "performance_by_adr_range.csv",
        index=False,
    )

    print(
        f"MAE: {row['MAE']:.4f}"
    )

    print(
        f"RMSE: {row['RMSE']:.4f}"
    )

    print(
        f"R2: {row['R2']:.4f}"
    )

    print(
        "Maximum prediction:",
        round(row["MaximumPrediction"], 4)
    )

    print(
        "Errors above 100:",
        row["ErrorsAbove100"]
    )

    print(
        "Errors above 500:",
        row["ErrorsAbove500"]
    )

    return row


# ==================================================
# 6. EVALUATE EXISTING XGBOOST MODELS
# ==================================================

for name, path in EXISTING_MODELS.items():

    print("\n" + "=" * 70)

    print(name)

    print("=" * 70)

    assert path.is_file(), path

    pipeline = joblib.load(path)

    row = evaluate(
        name=name,

        pipeline=pipeline,

        objective=(
            "Squared error + Log target"
            if name == "XGB_Original_Log"
            else "reg:squarederror"
        ),

        huber_slope=None,

        training_seconds=np.nan,

        model_path=path,

        existing=True,
    )

    # Bnet2aked en dol nafs el models el adeema

    expected_mae = (
        10.4165
        if name == "XGB_Original_Log"
        else 8.5629
    )

    assert abs(
        row["MAE"] - expected_mae
    ) < 0.0002

    print("Original model verification: PASSED")

    del pipeline


# ==================================================
# 7. TRAIN ROBUST XGBOOST MODELS
# ==================================================

for config in CONFIGURATIONS:

    name = config["Name"]

    print("\n" + "=" * 70)

    print(name)

    print("=" * 70)

    params = COMMON_PARAMS.copy()

    params["objective"] = config["Objective"]

    if config["HuberSlope"] is not None:

        params["huber_slope"] = (
            config["HuberSlope"]
        )

    print("Objective:", config["Objective"])

    print("Huber slope:", config["HuberSlope"])

    model = xgb.XGBRegressor(
        **params
    )

    # El targets hatfdal original ADR
    # Men 8eer log aw capping aw exclusion

    pipeline = make_optimized_pipeline(
        "regression",
        model,
        log_target=False,
    )

    print(
        "Training started...",
        flush=True,
    )

    start = perf_counter()

    pipeline.fit(X, y)

    training_seconds = (
        perf_counter() - start
    )

    print(
        f"Training completed: "
        f"{training_seconds:.2f} seconds"
    )

    trained_model = pipeline.named_steps[
        "model"
    ]

    # Bnet2aked en el training sha8al 3al GPU

    booster_config = json.loads(
        trained_model.get_booster().save_config()
    )

    device = booster_config[
        "learner"
    ]["generic_param"]["device"]

    print("Actual training device:", device)

    if not device.startswith("cuda"):

        raise RuntimeError(
            "GPU training was requested "
            "but CUDA was not used."
        )

    folder = OUT / name

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        folder / "pipeline.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
        compress=3,
    )

    # Save model configuration

    (folder / "config.json").write_text(
        json.dumps(
            {
                "parameters": params,

                "training_rows": len(X),

                "input_features": list(X.columns),

                "training_seconds": training_seconds,

                "actual_device": device,

                "target_modified": False,

                "test_evaluated": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Bnet2aked en el saved model
    # Beydeena nafs el predictions

    reloaded = joblib.load(
        model_path
    )

    np.testing.assert_allclose(
        pipeline.predict(V.iloc[:100]),

        reloaded.predict(V.iloc[:100]),

        rtol=1e-6,

        atol=1e-5,
    )

    print("Saved model verification: PASSED")

    del reloaded

    evaluate(
        name=name,

        pipeline=pipeline,

        objective=config["Objective"],

        huber_slope=config["HuberSlope"],

        training_seconds=training_seconds,

        model_path=model_path,

        existing=False,
    )

    del pipeline
    del model
    del trained_model


# ==================================================
# 8. FINAL COMPARISON
# ==================================================

comparison = pd.DataFrame(
    results
)

assert len(comparison) == 6

baseline_mae = comparison.loc[
    comparison["Model"] == "XGB_Original_Tuned",
    "MAE",
].iloc[0]

comparison["MAEImprovementPct"] = (
    100 * (
        baseline_mae - comparison["MAE"]
    ) / baseline_mae
)

comparison = comparison.sort_values(
    "MAE"
)

comparison.to_csv(
    OUT / "comparison.csv",
    index=False,
)

print("\n" + "=" * 70)

print("FINAL XGBOOST COMPARISON")

print("=" * 70)

print(
    comparison.round(4)
    .to_string(index=False)
)

band_results = pd.DataFrame(
    band_results
)

print("\nMAE BY ADR RANGE")

print(
    band_results.pivot(
        index="ADRRange",
        columns="Model",
        values="MAE",
    ).round(4).to_string()
)


# ==================================================
# 9. VISUALIZATIONS
# ==================================================

for metric in [
    "MAE",
    "RMSE",
    "R2",
    "MaximumAbsoluteError",
    "P99AbsoluteError",
    "ModelSizeMiB",
]:

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    bars = ax.bar(
        comparison["Model"],
        comparison[metric],
        color="steelblue",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
    )

    ax.set_title(
        f"Robust XGBoost - {metric}"
    )

    ax.set_ylabel(metric)

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric}_comparison.png",
        dpi=200,
    )

    plt.close(fig)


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
    figsize=(13, 6),
)

ax.set_title(
    "XGBoost MAE by ADR Range"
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
# 10. FINAL VERIFICATION
# ==================================================

assert len(X) == 56354

assert y.eq(5400).sum() == 1

assert len(V) == 11284

assert len(comparison) == 6

print("\n" + "=" * 70)

print("ROBUST XGBOOST EXPERIMENT COMPLETE")

print("=" * 70)

print("Existing models evaluated: 2")

print("New models trained: 4")

print("Training bookings excluded: ZERO")

print("Training targets modified: ZERO")

print("ADR 5400 retained: YES")

print("Test evaluation performed: NO")

print("Results:", OUT)
