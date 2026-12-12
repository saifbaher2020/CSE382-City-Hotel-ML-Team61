
import sys
import json
import hashlib
import gc
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Bnesta5dem nafs preprocessing
# W nafs CV folds beta3et Random Forest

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
    make_cv,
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
    / "xgb_cross_validation"
)

PREDICTIONS = OUT / "predictions"

FIGURES = OUT / "figures"

for folder in [OUT, PREDICTIONS, FIGURES]:

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

CHECKPOINT = OUT / "checkpoint.csv"

MANIFEST = OUT / "manifest.json"

SLOPES = [10, 20, 50]

METHODS = [
    "Original",
    "NonNegative",
]

# Nafs parameters el successful screening
# El base_score hayet7aseb mn training kol fold

COMMON_PARAMS = {
    "n_estimators": 1000,

    "max_depth": 12,

    "learning_rate": 0.04408468665669281,

    "subsample": 0.844272245515262,

    "colsample_bytree": 0.9342857174394806,

    "min_child_weight": 7,

    "gamma": 4.753270698287463,

    "reg_alpha": 9.836636547835806,

    "reg_lambda": 0.052583022174693,

    "objective": "reg:pseudohubererror",

    "tree_method": "hist",

    "device": "cuda",

    "random_state": 42,

    "n_jobs": 8,

    "verbosity": 1,
}


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def save_csv(frame, path):

    # Atomic save 3ashan el checkpoint
    # Mayebawazsh law el program wa2af

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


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
    }


# ==================================================
# 3. LOAD ORIGINAL DEVELOPMENT DATA
# ==================================================

print("=" * 70)
print("ROBUST XGBOOST - GROUPED CROSS VALIDATION")
print("=" * 70)

X, y, V, vy, groups = (
    load_optimized_development(
        "regression"
    )
)

groups = np.asarray(groups)

assert len(X) == 56354

assert len(V) == 11284

assert X.shape[1] == 17

assert X.index.equals(y.index)

assert V.index.equals(vy.index)

assert len(groups) == len(X)

assert y.eq(5400).sum() == 1

assert not set(X.index).intersection(V.index)

print("XGBoost version:", xgb.__version__)

print("Training rows:", len(X))

print("Original validation rows:", len(V))

print("Input features:", X.shape[1])

print("Huber slopes:", SLOPES)

print("New training runs: 15")

print("Total CV evaluations: 30")

print("ADR 5400: RETAINED")

print("Target capping: DISABLED")

print("Target exclusion: DISABLED")

print("Test evaluation: DISABLED")

print(
    "Negative training ADR values:",
    int((y < 0).sum())
)

# Bne7aded nafs grouped folds
# Beta3et el previous experiments

cv = make_cv("regression", 5)

folds = list(
    cv.split(X, y, groups)
)

assert len(folds) == 5

all_heldout = np.concatenate([
    val_idx
    for _, val_idx in folds
])

np.testing.assert_array_equal(
    np.sort(all_heldout),
    np.arange(len(X)),
)

for train_idx, val_idx in folds:

    assert set(
        groups[train_idx]
    ).isdisjoint(
        groups[val_idx]
    )

print("Group leakage: NONE")


# ==================================================
# 4. VERIFY EXPERIMENT CONFIGURATION
# ==================================================

# Bne7faz fingerprint lel data wel code
# 3ashan el automatic resume yeb2a safe

fingerprint = hashlib.sha256()

for frame in [X, y, V, vy]:

    fingerprint.update(
        pd.util.hash_pandas_object(
            frame,
            index=True,
        ).to_numpy().tobytes()
    )

fingerprint.update(
    pd.util.hash_pandas_object(
        pd.Series(groups),
        index=False,
    ).to_numpy().tobytes()
)

for train_idx, val_idx in folds:

    fingerprint.update(
        train_idx.tobytes()
    )

    fingerprint.update(
        val_idx.tobytes()
    )

source_paths = [
    Path(__file__).resolve(),

    ROOT / "src" / "preprocessing"
    / "optimized_pipeline.py",

    ROOT / "src" / "preprocessing"
    / "modeling_pipeline.py",

    ROOT / "src" / "preprocessing"
    / "preprocessor.py",
]

manifest = {
    "data_hash": fingerprint.hexdigest(),

    "source_hashes": {
        path.name: hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        for path in source_paths
    },

    "parameters": COMMON_PARAMS,

    "huber_slopes": SLOPES,

    "methods": METHODS,

    "folds": 5,

    "xgboost_version": xgb.__version__,

    "sklearn_version": sklearn.__version__,

    "numpy_version": np.__version__,

    "pandas_version": pd.__version__,
}

if MANIFEST.exists():

    previous = json.loads(
        MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if previous != manifest:

        raise RuntimeError(
            "Configuration changed. "
            "Previous results cannot be reused."
        )

else:

    assert not CHECKPOINT.exists()

    temporary = MANIFEST.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(MANIFEST)

print("Configuration verification: PASSED")


# ==================================================
# 5. LOAD PREVIOUS CHECKPOINT
# ==================================================

if CHECKPOINT.exists():

    completed = pd.read_csv(
        CHECKPOINT
    )

    assert not completed.duplicated(
        ["HuberSlope", "Fold", "Method"]
    ).any()

    assert set(
        completed["HuberSlope"]
    ).issubset(set(SLOPES))

    assert set(
        completed["Fold"]
    ).issubset(set(range(1, 6)))

    assert set(
        completed["Method"]
    ).issubset(set(METHODS))

    results = completed.to_dict(
        orient="records"
    )

else:

    completed = pd.DataFrame()

    results = []


# ==================================================
# 6. CROSS-VALIDATION
# ==================================================

for slope in SLOPES:

    for fold, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        path = (
            PREDICTIONS
            / f"huber_{slope}_fold_{fold}.csv"
        )

        # Law el fold already finished
        # Hanverify el results w ne3melo skip

        if not completed.empty:

            previous = completed.loc[
                (completed["HuberSlope"] == slope)
                & (completed["Fold"] == fold)
            ]

            if len(previous) > 0:

                assert len(previous) == 2

                assert set(
                    previous["Method"]
                ) == set(METHODS)

                assert path.exists()

                saved = pd.read_csv(path)

                np.testing.assert_array_equal(
                    saved["OriginalRowIndex"],
                    X.iloc[val_idx].index,
                )

                np.testing.assert_allclose(
                    saved["ActualADR"],
                    y.iloc[val_idx].to_numpy(),
                )

                np.testing.assert_allclose(
                    saved["NonNegative"],
                    np.maximum(
                        saved["Original"], 0
                    ),
                )

                for method in METHODS:

                    expected = previous.loc[
                        previous["Method"] == method,
                        "MAE"
                    ].iloc[0]

                    np.testing.assert_allclose(
                        mean_absolute_error(
                            saved["ActualADR"],
                            saved[method],
                        ),
                        expected,
                    )

                print(
                    f"Huber {slope} | Fold {fold}: "
                    "VERIFIED AND REUSED"
                )

                continue

        print("\n" + "=" * 70)

        print(
            f"HUBER {slope} - FOLD {fold}/5"
        )

        print("=" * 70)

        X_train = X.iloc[train_idx]

        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]

        y_val = y.iloc[val_idx]

        actual = y_val.to_numpy(
            dtype=float
        )

        print(
            "Training rows:",
            len(X_train),
        )

        print(
            "Held-out rows:",
            len(X_val),
        )

        print(
            "ADR 5400 in training:",
            int(y_train.eq(5400).sum()),
        )

        print(
            "ADR 5400 in held-out fold:",
            int(y_val.eq(5400).sum()),
        )

        # El base_score lazim mn training
        # Kol fold bas 3ashan no leakage

        params = COMMON_PARAMS.copy()

        params["huber_slope"] = slope

        params["base_score"] = float(
            y_train.median()
        )

        model = xgb.XGBRegressor(
            **params
        )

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

        pipeline.fit(
            X_train,
            y_train,
        )

        training_seconds = (
            perf_counter() - start
        )

        trained_model = pipeline.named_steps[
            "model"
        ]

        booster_config = json.loads(
            trained_model
            .get_booster()
            .save_config()
        )

        device = booster_config[
            "learner"
        ]["generic_param"]["device"]

        if not device.startswith("cuda"):

            raise RuntimeError(
                "CUDA training not detected."
            )

        print(
            "Training device:",
            device,
        )

        print(
            f"Training seconds: "
            f"{training_seconds:.2f}"
        )

        # Original predictions

        start = perf_counter()

        original = pipeline.predict(
            X_val
        ).astype(float)

        prediction_seconds = (
            perf_counter() - start
        )

        assert np.isfinite(original).all()

        # Negative predictions only
        # Mesh han8ayar ay training targets

        nonnegative = np.maximum(
            original,
            0.0,
        )

        assert (nonnegative >= 0).all()

        fold_predictions = pd.DataFrame({
            "HuberSlope": slope,

            "Fold": fold,

            "OriginalRowIndex": X_val.index,

            "ActualADR": actual,

            "Original": original,

            "NonNegative": nonnegative,
        })

        fold_results = []

        for method, predicted in [
            ("Original", original),
            ("NonNegative", nonnegative),
        ]:

            row = {
                "HuberSlope": slope,

                "Fold": fold,

                "Method": method,

                "TrainingRows": len(X_train),

                "HeldOutRows": len(X_val),

                "TrainingContains5400": int(
                    y_train.eq(5400).sum()
                ),

                "HeldOutContains5400": int(
                    y_val.eq(5400).sum()
                ),

                "BaseScore": params["base_score"],

                "SharedTrainingSeconds": (
                    training_seconds
                ),

                "SharedPredictionSeconds": (
                    prediction_seconds
                ),

                "Device": device,
            }

            row.update(
                calculate_metrics(
                    actual,
                    predicted,
                )
            )

            fold_results.append(row)

            print(
                f"{method:15s} | "
                f"MAE {row['MAE']:.4f} | "
                f"RMSE {row['RMSE']:.4f} | "
                f"R2 {row['R2']:.4f} | "
                f"Negative {row['NegativePredictions']}"
            )

        # Save after every completed training run

        save_csv(
            fold_predictions,
            path,
        )

        results.extend(fold_results)

        save_csv(
            pd.DataFrame(results),
            CHECKPOINT,
        )

        print(
            f"Huber {slope} | Fold {fold}: "
            "CHECKPOINT SAVED"
        )

        del pipeline
        del model
        del trained_model

        gc.collect()


# ==================================================
# 7. FINAL CV VERIFICATION
# ==================================================

fold_results = pd.DataFrame(
    results
)

assert len(fold_results) == 30

assert not fold_results.duplicated(
    ["HuberSlope", "Fold", "Method"]
).any()

assert (
    fold_results.groupby(
        ["HuberSlope", "Fold"]
    ).size().eq(2).all()
)

save_csv(
    fold_results,
    OUT / "fold_results.csv",
)

summary = []

band_results = []

bands = [
    ("Below 50", -np.inf, 50),

    ("50-100", 50, 100),

    ("100-150", 100, 150),

    ("150-200", 150, 200),

    ("200-300", 200, 300),

    ("300-500", 300, 500),

    ("500-1000", 500, 1000),

    ("1000+", 1000, np.inf),
]


# ==================================================
# 8. POOLED OUT-OF-FOLD RESULTS
# ==================================================

for slope in SLOPES:

    oof = pd.concat(
        [
            pd.read_csv(
                PREDICTIONS
                / f"huber_{slope}_fold_{fold}.csv"
            )

            for fold in range(1, 6)
        ],
        ignore_index=True,
    )

    assert len(oof) == 56354

    assert oof["OriginalRowIndex"].is_unique

    assert set(
        oof["OriginalRowIndex"]
    ) == set(X.index)

    np.testing.assert_allclose(
        oof["ActualADR"],
        y.loc[
            oof["OriginalRowIndex"]
        ].to_numpy(),
    )

    assert oof["ActualADR"].eq(5400).sum() == 1

    save_csv(
        oof,
        OUT / f"huber_{slope}_oof.csv",
    )

    actual = oof["ActualADR"].to_numpy()

    for method in METHODS:

        selected = fold_results.loc[
            (fold_results["HuberSlope"] == slope)
            & (fold_results["Method"] == method)
        ]

        assert len(selected) == 5

        predicted = oof[method].to_numpy()

        row = {
            "Model": f"Huber_{slope}",

            "HuberSlope": slope,

            "Method": method,

            "MeanMAE": selected["MAE"].mean(),

            "StdMAE": selected["MAE"].std(),

            "WorstFoldMAE": (
                selected["MAE"].max()
            ),

            "MeanRMSE": selected["RMSE"].mean(),

            "StdRMSE": selected["RMSE"].std(),

            "WorstFoldRMSE": (
                selected["RMSE"].max()
            ),

            "MeanR2": selected["R2"].mean(),

            "StdR2": selected["R2"].std(),

            "MeanTrainingSeconds": (
                selected["SharedTrainingSeconds"]
                .mean()
            ),
        }

        pooled = calculate_metrics(
            actual,
            predicted,
        )

        row.update({
            f"Pooled{key}": value

            for key, value in pooled.items()
        })

        # El 5400 included fel main metrics
        # El metric da diagnostic bas

        normal_mask = actual != 5400

        row["DiagnosticRMSEWithout5400"] = (
            np.sqrt(
                mean_squared_error(
                    actual[normal_mask],

                    predicted[normal_mask],
                )
            )
        )

        row["HeldOut5400Prediction"] = (
            predicted[actual == 5400][0]
        )

        summary.append(row)

        # Performance fel different ADR ranges

        for label, lower, upper in bands:

            mask = (
                (actual >= lower)
                & (actual < upper)
            )

            if not mask.any():

                continue

            band_results.append({
                "Model": f"Huber_{slope}",

                "Method": method,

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
            })

summary = pd.DataFrame(summary)

summary["Configuration"] = (
    summary["Model"]
    + " - "
    + summary["Method"]
)

summary = summary.sort_values(
    "MeanMAE"
)

save_csv(
    summary,
    OUT / "cv_summary.csv",
)

save_csv(
    pd.DataFrame(band_results),
    OUT / "performance_by_adr_range.csv",
)

print("\n" + "=" * 70)

print("FINAL CROSS-VALIDATION SUMMARY")

print("=" * 70)

print(
    summary.round(4)
    .to_string(index=False)
)


# ==================================================
# 9. ORIGINAL VALIDATION CONSTRAINT CHECK
# ==================================================

# Hanload el already trained full models
# Mesh hantrain tany

validation_results = []

for slope in SLOPES:

    path = (
        BASE / "robustness"
        / "robust_xgb_training"
        / f"XGB_Huber_{slope}"
        / "pipeline.joblib"
    )

    assert path.is_file(), path

    pipeline = joblib.load(path)

    actual = vy.to_numpy(dtype=float)

    original = pipeline.predict(V).astype(float)

    expected_mae = {
        10: 7.2008,
        20: 7.3610,
        50: 7.6027,
    }[slope]

    assert abs(
        mean_absolute_error(
            actual,
            original,
        ) - expected_mae
    ) < 0.0002

    for method, predicted in [
        ("Original", original),

        (
            "NonNegative",
            np.maximum(original, 0),
        ),
    ]:

        row = {
            "Model": f"Huber_{slope}",

            "Method": method,
        }

        row.update(
            calculate_metrics(
                actual,
                predicted,
            )
        )

        validation_results.append(row)

    del pipeline

    gc.collect()

validation_results = pd.DataFrame(
    validation_results
)

save_csv(
    validation_results,
    OUT / "validation_constraint_comparison.csv",
)

print("\n" + "=" * 70)

print("VALIDATION CONSTRAINT COMPARISON")

print("=" * 70)

print(
    validation_results.round(4)
    .to_string(index=False)
)


# ==================================================
# 10. CREATE FIGURES
# ==================================================

for metric in [
    "MeanMAE",
    "MeanRMSE",
    "MeanR2",
    "PooledP99AbsoluteError",
    "PooledNegativePredictions",
    "DiagnosticRMSEWithout5400",
]:

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    bars = ax.bar(
        summary["Configuration"],
        summary[metric],
        color="steelblue",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
    )

    ax.set_title(
        f"Robust XGBoost CV - {metric}"
    )

    ax.set_ylabel(metric)

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# Fold by fold comparison

for metric in ["MAE", "RMSE"]:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for slope in SLOPES:

        selected = fold_results.loc[
            (fold_results["HuberSlope"] == slope)

            & (
                fold_results["Method"]
                == "NonNegative"
            )
        ].sort_values("Fold")

        ax.plot(
            selected["Fold"],
            selected[metric],
            marker="o",
            label=f"Huber {slope}",
        )

    ax.set_xticks(
        range(1, 6)
    )

    ax.set_xlabel("Fold")

    ax.set_ylabel(metric)

    ax.set_title(
        f"Non-negative XGBoost - {metric}"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"fold_{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# ==================================================
# 11. FINAL CHECKS
# ==================================================

assert len(X) == 56354

assert len(V) == 11284

assert y.eq(5400).sum() == 1

assert len(summary) == 6

assert len(validation_results) == 6

total_seconds = (
    fold_results.drop_duplicates(
        ["HuberSlope", "Fold"]
    )["SharedTrainingSeconds"].sum()
)

print("\n" + "=" * 70)

print("ROBUST XGBOOST CV COMPLETE")

print("=" * 70)

print("Completed training runs: 15/15")

print("Completed evaluations: 30/30")

print("OOF predictions per configuration: 56354")

print("Full validation models verified: 3/3")

print("Group leakage: NONE")

print("Training targets modified: ZERO")

print("Training bookings excluded: ZERO")

print("ADR 5400 retained: YES")

print("Test evaluation performed: NO")

print(
    "Total recorded training minutes:",
    round(total_seconds / 60, 2),
)

print("\nResults:", OUT)
