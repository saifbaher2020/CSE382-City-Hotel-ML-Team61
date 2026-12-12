
"""Post-test regression robustness development.

Five-fold grouped cross-validation on original training data.
No new final test evaluation.
"""

import sys
import json
import time
import hashlib
import os
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from threadpoolctl import threadpool_limits

from target_treatment_experiment import (
    ROOT,
    RF_PARAMS,
    EXPERIMENTS,
    prepare_training_data,
    calculate_metrics,
    sha256_file,
    load_optimized_development,
    make_optimized_pipeline,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

REG = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

OUTPUT = (
    REG / "robustness"
    / "cross_validation"
)

CHECKPOINT = OUTPUT / "checkpoint.csv"

PREDICTIONS = OUTPUT / "predictions"

MANIFEST = OUTPUT / "manifest.json"

SELECTED_IDS = [
    "log_target",
    "cap_999",
    "exclude_5400",
]

CANDIDATES = [
    e for e in EXPERIMENTS
    if e["id"] in SELECTED_IDS
]

OUTLIER_INDEX = 8455

N_SPLITS = 5

SEED = 42

EXPECTED_FOLD_SIZES = [
    (45021, 11333),
    (45045, 11309),
    (45561, 10793),
    (44836, 11518),
    (44953, 11401),
]


# ==========================================================
# SAFE SAVING
# ==========================================================

def save_csv_atomic(frame, path):

    temporary = path.with_suffix(".tmp")

    frame.to_csv(temporary, index=False)

    os.replace(temporary, path)


def save_json_atomic(data, path):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )

    os.replace(temporary, path)


# ==========================================================
# VERIFY INPUTS AND EXPERIMENT CONFIGURATION
# ==========================================================

def verify_manifest(X, y, groups, splits):

    import sklearn

    sources = [
        ROOT / "data" / "H2.csv",
        ROOT / "outputs" / "splits"
        / "split_assignments.csv",
        ROOT / "outputs" / "audit"
        / "modeling_eligibility.csv",
        ROOT / "src" / "preprocessing"
        / "modeling_pipeline.py",
        ROOT / "src" / "preprocessing"
        / "optimized_pipeline.py",
        ROOT / "src" / "preprocessing"
        / "preprocessor.py",
        Path(__file__).resolve(),
        Path(__file__).resolve().parent
        / "target_treatment_experiment.py",
        REG / "robustness"
        / "target_treatment"
        / "comparison.csv",
    ]

    fold_information = []

    for i, (tr, va) in enumerate(splits, start=1):

        train_indices = X.index.to_numpy()[tr]

        val_indices = X.index.to_numpy()[va]

        fold_information.append({
            "fold": i,
            "training_rows": len(tr),
            "validation_rows": len(va),
            "training_indices_sha256":
                hashlib.sha256(
                    train_indices.astype(
                        np.int64
                    ).tobytes()
                ).hexdigest(),
            "validation_indices_sha256":
                hashlib.sha256(
                    val_indices.astype(
                        np.int64
                    ).tobytes()
                ).hexdigest(),
        })

    current = {
        "scope": "post-test development CV",
        "original_test_reused": False,
        "training_rows": len(X),
        "features": list(X.columns),
        "random_seed": SEED,
        "folds": fold_information,
        "candidates": CANDIDATES,
        "hyperparameters": RF_PARAMS,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "files": {
            str(p.relative_to(ROOT)):
                sha256_file(p)
            for p in sources
        },
    }

    if MANIFEST.exists():

        existing = json.loads(
            MANIFEST.read_text(
                encoding="utf-8"
            )
        )

        if existing != current:

            raise RuntimeError(
                "Experiment configuration changed. "
                "Existing results must be preserved "
                "before continuing."
            )

    else:

        save_json_atomic(
            current, MANIFEST
        )

    print("Experiment manifest: VERIFIED")


# ==========================================================
# LOAD COMPLETED FOLDS
# ==========================================================

def load_checkpoint():

    if not CHECKPOINT.exists():

        return []

    frame = pd.read_csv(CHECKPOINT)

    assert not frame.duplicated(
        ["ExperimentID", "Fold"]
    ).any()

    valid_ids = set(SELECTED_IDS)

    assert set(
        frame["ExperimentID"]
    ).issubset(valid_ids)

    assert frame["Fold"].between(
        1, N_SPLITS
    ).all()

    rows = frame.to_dict("records")

    print(
        f"Completed folds available: "
        f"{len(rows)}"
    )

    return rows


# ==========================================================
# RUN ONE FOLD
# ==========================================================

def run_fold(
    experiment,
    fold,
    X_train,
    y_train,
    X_valid,
    y_valid,
):

    print("\n" + "=" * 70)

    print(
        f"{experiment['name']} | "
        f"FOLD {fold}/{N_SPLITS}"
    )

    print("=" * 70)

    X_fit, y_fit, information = (
        prepare_training_data(
            X_train,
            y_train,
            experiment,
        )
    )

    print(
        f"Training rows before treatment: "
        f"{len(X_train)}"
    )

    print(
        f"Training rows after treatment: "
        f"{len(X_fit)}"
    )

    print(
        f"Validation rows: {len(X_valid)}"
    )

    for key, value in information.items():

        print(f"{key}: {value}")

    model = RandomForestRegressor(
        **RF_PARAMS,
        verbose=1,
    )

    pipeline = make_optimized_pipeline(
        task="regression",
        model=model,
        reducer=None,
        dense=False,
        log_target=information["LogTarget"],
    )

    start = time.perf_counter()

    pipeline.fit(X_fit, y_fit)

    elapsed = time.perf_counter() - start

    prediction = pipeline.predict(
        X_valid
    )

    actual = y_valid.to_numpy()

    assert np.isfinite(
        prediction
    ).all()

    metrics = calculate_metrics(
        actual,
        prediction,
    )

    # For a capped Random Forest, predictions
    # should not exceed the fitted target ceiling.

    if information["CapThreshold"] is not None:

        assert prediction.max() <= (
            information["CapThreshold"] + 1e-6
        )

    result = {
        "ExperimentID": experiment["id"],
        "Experiment": experiment["name"],
        "Fold": fold,
        "TrainingRowsBeforeTreatment":
            len(X_train),
        **information,
        "ValidationRows": len(X_valid),
        "TrainingOutlierPresent":
            OUTLIER_INDEX in X_train.index,
        "ValidationOutlierPresent":
            OUTLIER_INDEX in X_valid.index,
        "TrainingSeconds": elapsed,
        **metrics,
    }

    predictions = pd.DataFrame({
        "OriginalRowIndex": X_valid.index,
        "ActualADR": actual,
        "PredictedADR": prediction,
        "Error": prediction - actual,
        "AbsoluteError": np.abs(
            prediction - actual
        ),
    })

    path = (
        PREDICTIONS
        / f"{experiment['id']}_fold_{fold}.csv"
    )

    save_csv_atomic(predictions, path)

    result["PredictionSHA256"] = (
        sha256_file(path)
    )

    print("\nFOLD RESULTS")

    for key, value in metrics.items():

        print(f"{key}: {value:.4f}")

    print(
        f"Training time: {elapsed:.2f} s"
    )

    del pipeline
    del model

    gc.collect()

    return result


# ==========================================================
# VERIFY REUSED FOLD
# ==========================================================

def verify_completed_fold(
    result,
    X_valid,
    y_valid,
):

    path = (
        PREDICTIONS
        / (
            f"{result['ExperimentID']}"
            f"_fold_{int(result['Fold'])}.csv"
        )
    )

    assert path.exists()

    assert sha256_file(path) == (
        result["PredictionSHA256"]
    )

    frame = pd.read_csv(path)

    np.testing.assert_array_equal(
        frame["OriginalRowIndex"].to_numpy(),
        X_valid.index.to_numpy(),
    )

    np.testing.assert_allclose(
        frame["ActualADR"].to_numpy(),
        y_valid.to_numpy(),
    )

    recalculated = calculate_metrics(
        frame["ActualADR"],
        frame["PredictedADR"],
    )

    for key, value in recalculated.items():

        np.testing.assert_allclose(
            value,
            result[key],
            rtol=1e-6,
            atol=1e-6,
        )

    print(
        f"REUSED AND VERIFIED: "
        f"{result['Experiment']} "
        f"| Fold {result['Fold']}"
    )


# ==========================================================
# AGGREGATE ALL FOLD RESULTS
# ==========================================================

def summarize(results, X, y):

    rows = []

    for experiment in CANDIDATES:

        key = experiment["id"]

        frame = results.loc[
            results["ExperimentID"].eq(key)
        ]

        assert len(frame) == N_SPLITS

        predictions = []

        for fold in range(1, N_SPLITS + 1):

            path = (
                PREDICTIONS
                / f"{key}_fold_{fold}.csv"
            )

            predictions.append(
                pd.read_csv(path)
            )

        oof = pd.concat(
            predictions,
            ignore_index=True,
        )

        assert len(oof) == len(X)

        assert oof[
            "OriginalRowIndex"
        ].is_unique

        np.testing.assert_array_equal(
            np.sort(
                oof["OriginalRowIndex"]
            ),
            np.sort(X.index.to_numpy()),
        )

        oof = oof.set_index(
            "OriginalRowIndex"
        ).loc[X.index].reset_index()

        np.testing.assert_allclose(
            oof["ActualADR"].to_numpy(),
            y.to_numpy(),
        )

        actual = oof[
            "ActualADR"
        ].to_numpy()

        predicted = oof[
            "PredictedADR"
        ].to_numpy()

        pooled = calculate_metrics(
            actual, predicted
        )

        # Separate diagnostic for the extreme
        # held-out target. Official CV metrics
        # above always retain every observation.

        ordinary = (
            oof["OriginalRowIndex"]
            .ne(OUTLIER_INDEX)
            .to_numpy()
        )

        diagnostic_rmse = np.sqrt(
            mean_squared_error(
                actual[ordinary],
                predicted[ordinary],
            )
        )

        extreme = oof.loc[
            oof["OriginalRowIndex"]
            .eq(OUTLIER_INDEX)
        ]

        assert len(extreme) == 1

        row = {
            "ExperimentID": key,
            "Experiment": experiment["name"],
            "MeanMAE": frame["MAE"].mean(),
            "StdMAE": frame["MAE"].std(ddof=1),
            "WorstFoldMAE": frame["MAE"].max(),
            "MeanRMSE": frame["RMSE"].mean(),
            "StdRMSE": frame["RMSE"].std(ddof=1),
            "WorstFoldRMSE": frame["RMSE"].max(),
            "MeanR2": frame["R2"].mean(),
            "StdR2": frame["R2"].std(ddof=1),
            "PooledMAE": pooled["MAE"],
            "PooledRMSE": pooled["RMSE"],
            "PooledR2": pooled["R2"],
            "PooledMedianAbsoluteError":
                pooled["MedianAbsoluteError"],
            "PooledP95AbsoluteError":
                pooled["P95AbsoluteError"],
            "PooledP99AbsoluteError":
                pooled["P99AbsoluteError"],
            "MaximumAbsoluteError":
                pooled["MaximumAbsoluteError"],
            "MaximumPrediction":
                pooled["MaximumPrediction"],
            "ErrorsAbove500":
                pooled["ErrorsAbove500"],
            "MeanTrainingSeconds":
                frame["TrainingSeconds"].mean(),
            "DiagnosticRMSEWithout5400":
                diagnostic_rmse,
            "HeldOut5400Prediction":
                float(
                    extreme["PredictedADR"].iloc[0]
                ),
        }

        rows.append(row)

        save_csv_atomic(
            oof,
            OUTPUT / f"{key}_oof_predictions.csv",
        )

    summary = pd.DataFrame(rows)

    # Historical reference from completed
    # original Random Forest Optuna CV.
    # Rounded metrics, not a new CV experiment.

    reference = {
        "ExperimentID": "original",
        "Experiment": "Original Tuned RF",
        "MeanMAE": 8.6770,
        "StdMAE": 0.3532,
        "MeanRMSE": 26.1587,
        "StdRMSE": 16.0157,
        "MeanR2": 0.6379,
        "StdR2": 0.2708,
        "MeanTrainingSeconds": 188.9056,
        "Source": "Historical Optuna CV",
    }

    summary["Source"] = (
        "New robustness CV"
    )

    summary = pd.concat(
        [
            pd.DataFrame([reference]),
            summary,
        ],
        ignore_index=True,
    )

    summary["MAEReductionPct"] = (
        100 * (
            reference["MeanMAE"]
            - summary["MeanMAE"]
        ) / reference["MeanMAE"]
    )

    summary["RMSEReductionPct"] = (
        100 * (
            reference["MeanRMSE"]
            - summary["MeanRMSE"]
        ) / reference["MeanRMSE"]
    )

    save_csv_atomic(
        summary,
        OUTPUT / "cv_summary.csv",
    )

    return summary


# ==========================================================
# VISUALIZATION
# ==========================================================

def generate_figures(results, summary):

    folder = OUTPUT / "figures"

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
    })

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            folder / name,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

    # Mean CV metrics and standard deviation.

    comparisons = [
        ("MeanMAE", "StdMAE", "CV MAE"),
        ("MeanRMSE", "StdRMSE", "CV RMSE"),
        ("MeanR2", "StdR2", "CV R2"),
    ]

    for metric, deviation, title in comparisons:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        bars = ax.bar(
            summary["Experiment"],
            summary[metric],
            yerr=summary[deviation],
            capsize=5,
            color=[
                "#64748B",
                "#3979C5",
                "#16865B",
                "#D97706",
            ],
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=5,
        )

        ax.set_title(
            f"{title}: Mean and Fold SD"
        )

        ax.tick_params(
            axis="x",
            rotation=15,
        )

        ax.margins(y=0.25)

        save(
            fig,
            f"{metric.lower()}.png",
        )

    # Performance across individual folds.

    for metric in ["MAE", "RMSE", "R2"]:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for experiment in CANDIDATES:

            frame = results.loc[
                results["ExperimentID"].eq(
                    experiment["id"]
                )
            ].sort_values("Fold")

            ax.plot(
                frame["Fold"],
                frame[metric],
                marker="o",
                linewidth=2,
                label=experiment["name"],
            )

        ax.set_xticks(
            range(1, 6)
        )

        ax.set_xlabel("CV Fold")

        ax.set_ylabel(metric)

        ax.set_title(
            f"{metric} Across CV Folds"
        )

        ax.legend()

        save(
            fig,
            f"fold_{metric.lower()}.png",
        )

    # Pooled prediction error.

    new = summary.loc[
        summary["ExperimentID"].ne(
            "original"
        )
    ]

    for metric in [
        "PooledMAE",
        "PooledRMSE",
        "PooledP95AbsoluteError",
        "MaximumAbsoluteError",
    ]:

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        bars = ax.bar(
            new["Experiment"],
            new[metric],
            color="#3979C5",
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
        )

        ax.set_title(metric)

        ax.margins(y=0.2)

        save(
            fig,
            f"{metric.lower()}.png",
        )

    print("\nGenerated 10 CV comparison graphs.")


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("REGRESSION ROBUSTNESS CROSS-VALIDATION")
    print("=" * 70)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTIONS.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y, V, vy, groups = (
        load_optimized_development(
            "regression"
        )
    )

    assert X.shape == (56354, 17)

    assert V.shape == (11284, 17)

    assert X.index.equals(y.index)

    assert X.index.is_unique

    assert y.loc[OUTLIER_INDEX] == 5400

    assert not set(
        X.index
    ).intersection(V.index)

    groups = np.asarray(groups)

    assert len(groups) == len(X)

    print(f"Training records: {len(X)}")

    print(f"Input features: {X.shape[1]}")

    print(
        "Original validation not used in CV."
    )

    print(
        "Original test not evaluated."
    )

    cv = GroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(X, y, groups)
    )

    validation_positions = []

    print("\nFOLD INTEGRITY CHECK")

    for fold, (tr, va) in enumerate(
        splits,
        start=1,
    ):

        overlap = set(
            groups[tr]
        ).intersection(groups[va])

        assert len(overlap) == 0

        assert (
            len(tr), len(va)
        ) == EXPECTED_FOLD_SIZES[fold - 1]

        validation_positions.extend(
            va.tolist()
        )

        print(
            f"Fold {fold}: "
            f"Train={len(tr)} | "
            f"Validation={len(va)} | "
            f"Group overlap={len(overlap)}"
        )

    np.testing.assert_array_equal(
        np.sort(validation_positions),
        np.arange(len(X)),
    )

    print("Fold integrity: PASSED")

    verify_manifest(
        X, y, groups, splits
    )

    results = load_checkpoint()

    completed = {
        (
            row["ExperimentID"],
            int(row["Fold"]),
        ): row
        for row in results
    }

    total = len(CANDIDATES) * N_SPLITS

    for experiment in CANDIDATES:

        for fold, (tr, va) in enumerate(
            splits,
            start=1,
        ):

            key = (
                experiment["id"],
                fold,
            )

            X_train = X.iloc[tr]

            y_train = y.iloc[tr]

            X_valid = X.iloc[va]

            y_valid = y.iloc[va]

            if key in completed:

                verify_completed_fold(
                    completed[key],
                    X_valid,
                    y_valid,
                )

                continue

            result = run_fold(
                experiment,
                fold,
                X_train,
                y_train,
                X_valid,
                y_valid,
            )

            results.append(result)

            completed[key] = result

            save_csv_atomic(
                pd.DataFrame(results),
                CHECKPOINT,
            )

            print(
                f"\nPROGRESS: "
                f"{len(results)}/{total} "
                "folds completed"
            )

            print("Checkpoint saved.")

    results = pd.DataFrame(results)

    assert len(results) == total

    save_csv_atomic(
        results,
        OUTPUT / "fold_results.csv",
    )

    summary = summarize(
        results, X, y
    )

    generate_figures(
        results, summary
    )

    verify_manifest(
        X, y, groups, splits
    )

    columns = [
        "Experiment",
        "MeanMAE",
        "StdMAE",
        "MeanRMSE",
        "StdRMSE",
        "MeanR2",
        "MAEReductionPct",
        "RMSEReductionPct",
    ]

    print("\n" + "=" * 80)
    print("FINAL ROBUSTNESS CV COMPARISON")
    print("=" * 80)

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nADDITIONAL ROBUSTNESS METRICS")

    print(
        summary.loc[
            summary["ExperimentID"].ne(
                "original"
            ),
            [
                "Experiment",
                "PooledMAE",
                "PooledRMSE",
                "PooledR2",
                "PooledP95AbsoluteError",
                "MaximumAbsoluteError",
                "MaximumPrediction",
                "DiagnosticRMSEWithout5400",
                "HeldOut5400Prediction",
            ],
        ].round(4).to_string(index=False)
    )

    print(f"\nOutputs: {OUTPUT}")

    print("Original dataset preserved.")
    print("Original fitted models preserved.")
    print("Original test results preserved.")
    print("No new final test evaluation.")

    print(
        "\nROBUSTNESS CROSS-VALIDATION COMPLETE."
    )


if __name__ == "__main__":

    with threadpool_limits(limits=4):

        main()
