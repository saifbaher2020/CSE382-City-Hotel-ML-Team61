
import sys
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Bnesta5dem nafs preprocessing functions
# W nafs grouped cross-validation el adeema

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

OUT = (
    ROOT / "outputs" / "milestone2"
    / "regression" / "robustness"
    / "aggregation_cross_validation"
)

FIGURES = OUT / "figures"
PREDICTIONS = OUT / "predictions"

for folder in [OUT, FIGURES, PREDICTIONS]:

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

CHECKPOINT = OUT / "checkpoint.csv"

MANIFEST = OUT / "manifest.json"

# Nafs hyperparameters el RF el asli
# Mesh han8ayar ay parameter fel experiment da

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.6,
    "criterion": "squared_error",
    "random_state": 42,
    "n_jobs": 8,
}

METHODS = [
    "Original_Mean",
    "Median",
    "Trimmed_Mean_10",
    "Trimmed_Mean_20",
    "Winsorized_Mean_10",
]


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def save_csv(frame, path):

    # Save temporary file first
    # 3ashan law el program wa2af
    # el checkpoint mayebawazsh

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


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


def aggregate_predictions(values):

    # Bnerateb predictions kol booking mara wa7da
    # W nesta5demhom le kol el methods

    ordered = np.sort(
        values,
        axis=1,
    )

    n = values.shape[1]

    k10 = int(n * 0.10)

    k20 = int(n * 0.20)

    lower = ordered[:, k10:k10 + 1]

    upper = ordered[:, -k10 - 1:-k10]

    return {
        "Original_Mean": values.mean(axis=1),

        "Median": np.median(
            values,
            axis=1,
        ),

        "Trimmed_Mean_10": (
            ordered[:, k10:-k10]
            .mean(axis=1)
        ),

        "Trimmed_Mean_20": (
            ordered[:, k20:-k20]
            .mean(axis=1)
        ),

        "Winsorized_Mean_10": (
            np.clip(
                values,
                lower,
                upper,
            ).mean(axis=1)
        ),
    }


# ==================================================
# 3. LOAD ORIGINAL TRAINING DATA
# ==================================================

print("=" * 70)
print("ROBUST RANDOM FOREST - GROUPED CROSS VALIDATION")
print("=" * 70)

X, y, V, vy, groups = (
    load_optimized_development("regression")
)

groups = np.asarray(groups)

assert len(X) == 56354

assert X.shape[1] == 17

assert X.index.equals(y.index)

assert len(groups) == len(X)

assert y.eq(5400).sum() == 1

assert not set(X.index).intersection(V.index)

# Mesh hanesta5dem el original validation
# Fel experiment da, training partition bas

del V, vy

cv = make_cv("regression", 5)

folds = list(
    cv.split(X, y, groups)
)

assert len(folds) == 5

all_heldout = np.concatenate(
    [val_idx for _, val_idx in folds]
)

np.testing.assert_array_equal(
    np.sort(all_heldout),
    np.arange(len(X)),
)

print("Training records:", len(X))

print("Input features:", X.shape[1])

print("Number of folds:", len(folds))

print("Aggregation methods:", len(METHODS))

print("Planned total model fits: 5")

print("Total evaluations: 25")

print("ADR 5400: RETAINED")

print("Target capping: DISABLED")

print("Target exclusion: DISABLED")

print("Test evaluation: DISABLED")


# ==================================================
# 4. VERIFY DATA AND CONFIGURATION
# ==================================================

# Bne3mel fingerprint lel data wel folds
# 3ashan el resume yeb2a safe

fingerprint = hashlib.sha256()

for frame in [X, y]:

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

    assert set(
        groups[train_idx]
    ).isdisjoint(
        groups[val_idx]
    )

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

source_hashes = {
    path.name: hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    for path in source_paths
}

manifest = {
    "data_hash": fingerprint.hexdigest(),

    "source_hashes": source_hashes,

    "rf_parameters": RF_PARAMS,

    "methods": METHODS,

    "folds": 5,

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
            "Existing results cannot be reused safely."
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

print("\nConfiguration verification: PASSED")

print("Group leakage: NONE")


# ==================================================
# 5. RESUME PREVIOUS RESULTS
# ==================================================

if CHECKPOINT.exists():

    completed = pd.read_csv(
        CHECKPOINT
    )

    assert not completed.duplicated(
        ["Fold", "Method"]
    ).any()

    assert set(
        completed["Fold"]
    ).issubset(
        set(range(1, 6))
    )

    assert set(
        completed["Method"]
    ).issubset(
        set(METHODS)
    )

    results = completed.to_dict(
        orient="records"
    )

else:

    completed = pd.DataFrame()

    results = []


# ==================================================
# 6. CROSS-VALIDATION LOOP
# ==================================================

for fold, (train_idx, val_idx) in enumerate(
    folds,
    start=1,
):

    prediction_path = (
        PREDICTIONS / f"fold_{fold}.csv"
    )

    if not completed.empty:

        previous_rows = completed.loc[
            completed["Fold"] == fold
        ]

        if len(previous_rows) > 0:

            assert len(previous_rows) == 5

            assert set(
                previous_rows["Method"]
            ) == set(METHODS)

            assert prediction_path.exists()

            saved = pd.read_csv(
                prediction_path
            )

            np.testing.assert_array_equal(
                saved["OriginalRowIndex"],
                X.iloc[val_idx].index,
            )

            np.testing.assert_allclose(
                saved["ActualADR"],
                y.iloc[val_idx].to_numpy(),
            )

            for method in METHODS:

                expected = previous_rows.loc[
                    previous_rows["Method"] == method,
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
                f"\nFold {fold}: "
                "VERIFIED AND REUSED"
            )

            continue

    print("\n" + "=" * 70)

    print(f"FOLD {fold}/5")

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
        len(X_train)
    )

    print(
        "Held-out rows:",
        len(X_val)
    )

    print(
        "ADR 5400 in training:",
        int(y_train.eq(5400).sum())
    )

    print(
        "ADR 5400 in held-out fold:",
        int(y_val.eq(5400).sum())
    )

    # Hantrain model wa7ed bas fel fold
    # W kol methods hate5od nafs el trees

    model = RandomForestRegressor(
        **RF_PARAMS
    )

    pipeline = make_optimized_pipeline(
        "regression",
        model,
        log_target=False,
    )

    print(
        "\nTraining Random Forest...",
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

    print(
        f"Training complete: "
        f"{training_seconds:.2f} seconds"
    )

    # Original RF prediction
    # 3ashan net2aked en el manual mean sa7

    original_predictions = pipeline.predict(
        X_val
    )

    # Extract prediction kol tree

    start = perf_counter()

    prepared = pipeline.named_steps[
        "preprocessor"
    ].transform(X_val)

    forest = pipeline.named_steps[
        "model"
    ]

    tree_predictions = np.empty(
        (
            len(X_val),
            len(forest.estimators_),
        ),
        dtype=np.float64,
    )

    for i, tree in enumerate(
        forest.estimators_
    ):

        tree_predictions[:, i] = (
            tree.predict(prepared)
        )

        if (i + 1) % 100 == 0:

            print(
                f"Extracted trees: "
                f"{i + 1}/300",
                flush=True,
            )

    assert np.isfinite(
        tree_predictions
    ).all()

    extraction_seconds = (
        perf_counter() - start
    )

    aggregated = aggregate_predictions(
        tree_predictions
    )

    np.testing.assert_allclose(
        aggregated["Original_Mean"],
        original_predictions,
        rtol=1e-9,
        atol=1e-7,
    )

    print(
        "Original mean reconstruction: PASSED"
    )

    fold_predictions = pd.DataFrame({
        "Fold": fold,

        "OriginalRowIndex": X_val.index,

        "ActualADR": actual,

        "TreesPredicting5400": (
            np.isclose(
                tree_predictions,
                5400,
                rtol=0,
                atol=1e-8,
            ).sum(axis=1)
        ),

        "MaximumTreePrediction": (
            tree_predictions.max(axis=1)
        ),
    })

    fold_results = []

    for method in METHODS:

        predicted = aggregated[method]

        assert np.isfinite(
            predicted
        ).all()

        fold_predictions[method] = predicted

        row = {
            "Fold": fold,

            "Method": method,

            "TrainingRows": len(X_train),

            "HeldOutRows": len(X_val),

            "PreparedFeatures": (
                prepared.shape[1]
            ),

            "TrainingContains5400": int(
                y_train.eq(5400).sum()
            ),

            "HeldOutContains5400": int(
                y_val.eq(5400).sum()
            ),

            "SharedTrainingSeconds": (
                training_seconds
            ),

            "SharedExtractionSeconds": (
                extraction_seconds
            ),
        }

        row.update(
            calculate_metrics(
                actual,
                predicted,
            )
        )

        fold_results.append(row)

        print(
            f"{method:22s} | "
            f"MAE {row['MAE']:.4f} | "
            f"RMSE {row['RMSE']:.4f} | "
            f"R2 {row['R2']:.4f}"
        )

    # Bne7faz el results ba3d kol fold
    # 3ashan law el training wa2af
    # man3eedsh el completed folds

    save_csv(
        fold_predictions,
        prediction_path,
    )

    results.extend(fold_results)

    save_csv(
        pd.DataFrame(results),
        CHECKPOINT,
    )

    print(
        f"Fold {fold}: CHECKPOINT SAVED"
    )

    del pipeline
    del forest
    del model
    del prepared
    del tree_predictions
    del aggregated


# ==================================================
# 7. VERIFY COMPLETE RESULTS
# ==================================================

fold_results = pd.DataFrame(
    results
).sort_values(
    ["Fold", "Method"]
)

assert len(fold_results) == 25

assert not fold_results.duplicated(
    ["Fold", "Method"]
).any()

assert (
    fold_results.groupby("Fold")
    .size().eq(5).all()
)

save_csv(
    fold_results,
    OUT / "fold_results.csv",
)

# Bnegama3 kol held-out predictions
# Kol booking lazim yet3emel prediction
# Mara wa7da bas le kol method

oof = pd.concat(
    [
        pd.read_csv(
            PREDICTIONS / f"fold_{i}.csv"
        )
        for i in range(1, 6)
    ],
    ignore_index=True,
)

assert len(oof) == 56354

assert oof["OriginalRowIndex"].is_unique

assert set(
    oof["OriginalRowIndex"]
) == set(X.index)

np.testing.assert_allclose(
    oof["ActualADR"].to_numpy(),

    y.loc[
        oof["OriginalRowIndex"]
    ].to_numpy(),
)

assert oof["ActualADR"].eq(5400).sum() == 1

save_csv(
    oof,
    OUT / "oof_predictions.csv",
)


# ==================================================
# 8. CROSS-VALIDATION SUMMARY
# ==================================================

summary = []

actual = oof["ActualADR"].to_numpy()

for method in METHODS:

    selected = fold_results.loc[
        fold_results["Method"] == method
    ]

    predicted = oof[method].to_numpy()

    pooled = calculate_metrics(
        actual,
        predicted,
    )

    row = {
        "Method": method,

        "MeanMAE": selected["MAE"].mean(),

        "StdMAE": selected["MAE"].std(),

        "WorstFoldMAE": selected["MAE"].max(),

        "MeanRMSE": selected["RMSE"].mean(),

        "StdRMSE": selected["RMSE"].std(),

        "WorstFoldRMSE": (
            selected["RMSE"].max()
        ),

        "MeanR2": selected["R2"].mean(),

        "StdR2": selected["R2"].std(),
    }

    row.update({
        f"Pooled{key}": value

        for key, value in pooled.items()
    })

    # Diagnostic bas
    # Mesh hansheel 5400 mn official metrics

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

summary = pd.DataFrame(summary)

original_mae = summary.loc[
    summary["Method"] == "Original_Mean",
    "MeanMAE",
].iloc[0]

original_rmse = summary.loc[
    summary["Method"] == "Original_Mean",
    "MeanRMSE",
].iloc[0]

summary["MAEImprovementPct"] = (
    100 * (
        original_mae - summary["MeanMAE"]
    ) / original_mae
)

summary["RMSEImprovementPct"] = (
    100 * (
        original_rmse - summary["MeanRMSE"]
    ) / original_rmse
)

summary = summary.sort_values(
    "MeanMAE"
)

save_csv(
    summary,
    OUT / "cv_summary.csv",
)

print("\n" + "=" * 70)

print("FINAL CROSS-VALIDATION SUMMARY")

print("=" * 70)

print(
    summary.round(4)
    .to_string(index=False)
)


# ==================================================
# 9. PERFORMANCE BY ADR RANGE
# ==================================================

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

band_results = []

for method in METHODS:

    predicted = oof[method].to_numpy()

    for label, lower, upper in bands:

        mask = (
            (actual >= lower)
            & (actual < upper)
        )

        if not mask.any():

            continue

        band_results.append({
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

            "Bias": np.mean(
                predicted[mask]
                - actual[mask]
            ),
        })

band_results = pd.DataFrame(
    band_results
)

save_csv(
    band_results,
    OUT / "performance_by_adr_range.csv",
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
# 10. EXTREME TREE ANALYSIS
# ==================================================

affected = oof.loc[
    oof["TreesPredicting5400"] > 0
].copy()

save_csv(
    affected,
    OUT / "extreme_tree_diagnostics.csv",
)

print("\nEXTREME TREE ANALYSIS")

print(
    "Affected held-out bookings:",
    len(affected),
)

print(
    "Maximum trees predicting 5400:",
    oof["TreesPredicting5400"].max(),
)

if not affected.empty:

    affected_results = []

    for method in METHODS:

        row = {"Method": method}

        row.update(
            calculate_metrics(
                affected["ActualADR"].to_numpy(),
                affected[method].to_numpy(),
            )
        )

        affected_results.append(row)

    affected_results = pd.DataFrame(
        affected_results
    )

    save_csv(
        affected_results,
        OUT / "affected_bookings_metrics.csv",
    )

    print(
        affected_results.round(4)
        .to_string(index=False)
    )


# ==================================================
# 11. GENERATE GRAPHS
# ==================================================

for metric in [
    "MeanMAE",

    "MeanRMSE",

    "MeanR2",

    "WorstFoldRMSE",

    "PooledP99AbsoluteError",

    "DiagnosticRMSEWithout5400",
]:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.bar(
        summary["Method"],
        summary[metric],
        color="steelblue",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
    )

    ax.set_title(
        f"Grouped CV - {metric}"
    )

    ax.set_ylabel(metric)

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# Fold-by-fold comparison

for metric in ["MAE", "RMSE"]:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for method in METHODS:

        selected = fold_results.loc[
            fold_results["Method"] == method
        ]

        ax.plot(
            selected["Fold"],
            selected[metric],
            marker="o",
            label=method,
        )

    ax.set_xticks(
        range(1, 6)
    )

    ax.set_xlabel("Fold")

    ax.set_ylabel(metric)

    ax.set_title(
        f"{metric} Across CV Folds"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"fold_{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# ADR range comparison
# El 1000+ band mafihash 8eer el extreme record
# Bnefselha fel graph bas 3ashan el scale

plot_bands = band_results.loc[
    band_results["ADRRange"] != "1000+"
]

pivot = plot_bands.pivot(
    index="ADRRange",
    columns="Method",
    values="MAE",
)

pivot = pivot.reindex(
    [label for label, _, _ in bands[:-1]]
).dropna(how="all")

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6),
)

ax.set_title(
    "CV MAE by ADR Range - Below 1000"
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
# 12. FINAL VERIFICATION
# ==================================================

assert len(X) == 56354

assert y.eq(5400).sum() == 1

assert len(fold_results) == 25

assert len(oof) == 56354

# Kol fold 3ando training time wa7ed
# Mesh hansum el time 5 marat

total_training_seconds = (
    fold_results.drop_duplicates("Fold")[
        "SharedTrainingSeconds"
    ].sum()
)

print("\n" + "=" * 70)

print("CROSS-VALIDATION COMPLETE")

print("=" * 70)

print("Completed folds: 5/5")

print("Completed evaluations: 25/25")

print("OOF predictions per method: 56354")

print("Group leakage: NONE")

print("Training targets modified: ZERO")

print("Training bookings excluded: ZERO")

print("Test evaluation performed: NO")

print(
    "Total recorded model training minutes:",
    round(total_training_seconds / 60, 2),
)

print("\nResults:", OUT)
