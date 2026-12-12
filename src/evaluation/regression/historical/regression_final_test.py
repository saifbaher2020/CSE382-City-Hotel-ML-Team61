
"""Final locked regression test evaluation."""

import sys
import json
import time
import hashlib
from pathlib import Path

import joblib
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


ROOT = Path(__file__).resolve().parents[4]

sys.path.insert(
    0, str(ROOT / "src" / "preprocessing")
)

from modeling_pipeline import (
    EXPECTED,
    load_development,
)

from optimized_pipeline import (
    prepare_features,
    load_optimized_development,
)


OUT = ROOT / "outputs"

M1 = OUT / "baselines_final" / "regression"

M2 = OUT / "milestone2"

OPT = OUT / "baselines_optimized" / "regression"

REG = M2 / "regression"

BASE = REG / "baselines"

TUNING = REG / "tuning"

OUTPUT = REG / "final_test"

SELECTED = "rf_optuna"


# ==========================================================
# FIXED MODEL LIST
# ==========================================================

MODELS = [
    (
        "m1_dummy",
        "M1 Dummy",
        M1 / "dummy_pipeline.joblib",
        "original",
        28.6372,
    ),
    (
        "m1_linear",
        "M1 Linear Regression",
        M1 / "linear_regression_pipeline.joblib",
        "original",
        16.8773,
    ),
    (
        "m2_dummy",
        "M2 Dummy",
        OPT / "dummy_pipeline.joblib",
        "optimized",
        28.6372,
    ),
    (
        "m2_linear",
        "M2 Linear Regression",
        OPT / "linear_regression_pipeline.joblib",
        "optimized",
        14.3543,
    ),
    (
        "rf_raw",
        "Random Forest Raw",
        BASE / "random_forest" / "rf_raw_pipeline.joblib",
        "optimized",
        8.7735,
    ),
    (
        "rf_log",
        "Random Forest Log",
        BASE / "random_forest" / "rf_log_pipeline.joblib",
        "optimized",
        8.2653,
    ),
    (
        "rf_optuna",
        "Random Forest Tuned",
        TUNING / "random_forest" / "rf_optuna_pipeline.joblib",
        "optimized",
        8.0220,
    ),
    (
        "xgb_raw",
        "XGBoost Raw",
        BASE / "xgboost" / "xgb_raw_pipeline.joblib",
        "optimized",
        9.5650,
    ),
    (
        "xgb_log",
        "XGBoost Log",
        BASE / "xgboost" / "xgb_log_pipeline.joblib",
        "optimized",
        10.4165,
    ),
    (
        "xgb_optuna",
        "XGBoost Tuned",
        TUNING / "xgboost" / "xgb_optuna_pipeline.joblib",
        "optimized",
        8.5629,
    ),
    (
        "ridge_raw",
        "Ridge Raw",
        BASE / "ridge" / "ridge_raw_pipeline.joblib",
        "optimized",
        14.9050,
    ),
    (
        "ridge_log",
        "Ridge Log",
        BASE / "ridge" / "ridge_log_pipeline.joblib",
        "optimized",
        14.3319,
    ),
    (
        "ridge_optuna",
        "Ridge Tuned",
        TUNING / "ridge" / "ridge_optuna_pipeline.joblib",
        "optimized",
        14.3324,
    ),
]


RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.6,
    "random_state": 42,
    "n_jobs": 8,
}


# ==========================================================
# FILE INTEGRITY
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4, allow_nan=False),
        encoding="utf-8",
    )


# ==========================================================
# METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if not np.isfinite(predicted).all():

        raise ValueError("Nonfinite predictions detected")

    errors = predicted - actual

    absolute = np.abs(errors)

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(actual, predicted)),
        "Bias": float(np.mean(errors)),
        "MedianAbsoluteError": float(
            np.median(absolute)
        ),
        "P95AbsoluteError": float(
            np.percentile(absolute, 95)
        ),
        "MaximumAbsoluteError": float(
            absolute.max()
        ),
        "Within10PctOfRows": float(
            100 * np.mean(absolute <= 10)
        ),
        "NegativePredictions": int(
            np.sum(predicted < 0)
        ),
    }


# ==========================================================
# VERIFY EXISTING MODELS BEFORE TEST EVALUATION
# ==========================================================

def verify_models():

    print("\n" + "=" * 65)
    print("VERIFYING SAVED MODELS ON VALIDATION DATA")
    print("=" * 65)

    _, _, V_original, vy_original, _ = (
        load_development("regression")
    )

    _, _, V_optimized, vy_optimized, _ = (
        load_optimized_development("regression")
    )

    np.testing.assert_array_equal(
        V_original.index,
        V_optimized.index,
    )

    np.testing.assert_array_equal(
        vy_original.to_numpy(),
        vy_optimized.to_numpy(),
    )

    assert len(V_original) == 11284

    rows = []

    for key, name, path, policy, expected_mae in MODELS:

        if not path.is_file():

            raise FileNotFoundError(path)

        pipeline = joblib.load(path)

        V = (
            V_original
            if policy == "original"
            else V_optimized
        )

        actual = vy_original

        assert list(pipeline.feature_names_in_) == list(V.columns)

        assert "reducer" not in pipeline.named_steps

        prediction = pipeline.predict(V)

        metrics = calculate_metrics(actual, prediction)

        # Published validation MAEs were rounded
        # to four decimal places.

        np.testing.assert_allclose(
            metrics["MAE"],
            expected_mae,
            rtol=0,
            atol=0.0002,
            err_msg=f"Validation mismatch: {name}",
        )

        prepared = len(
            pipeline.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        if key == SELECTED:

            model = pipeline.named_steps["model"]

            assert type(model).__name__ == (
                "RandomForestRegressor"
            )

            for parameter, expected in RF_PARAMS.items():

                assert model.get_params()[parameter] == expected

            assert prepared == 415

        rows.append({
            "ModelID": key,
            "Model": name,
            "FeaturePolicy": policy,
            "InputFeatures": V.shape[1],
            "PreparedFeatures": prepared,
            "ValidationMAE": metrics["MAE"],
            "ValidationRMSE": metrics["RMSE"],
            "ValidationR2": metrics["R2"],
            "PipelinePath": str(path.relative_to(ROOT)),
            "SHA256": sha256_file(path),
            "Selected": key == SELECTED,
        })

        print(
            f"{name}: "
            f"MAE={metrics['MAE']:.4f} | PASSED",
            flush=True,
        )

        del pipeline

    assert len(rows) == 13

    return pd.DataFrame(rows)


# ==========================================================
# LOCK MODEL SELECTION
# ==========================================================

def lock_selection(verified):

    selection = {
        "task": "regression",
        "target": "ADR",
        "selected_model_id": SELECTED,
        "selected_model": "Tuned Random Forest",
        "selection_metric": "MAE",
        "validation_mae": 8.0220,
        "mean_grouped_cv_mae": 8.6770,
        "grouped_cv_mae_std": 0.3532,
        "training_rows": 56354,
        "validation_rows": 11284,
        "training_policy": "Original training partition only",
        "pca_enabled": False,
        "log_target": False,
        "hyperparameters": RF_PARAMS,
        "retraining": False,
        "test_used_for_model_selection": False,
        "test_eligibility_rule": (
            "Exclude zero guests or zero nights, "
            "using the existing development-data rule"
        ),
        "dataset_sha256": sha256_file(
            ROOT / "data" / "H2.csv"
        ),
        "split_sha256": sha256_file(
            OUT / "splits" / "split_assignments.csv"
        ),
        "models": verified[
            ["ModelID", "PipelinePath", "SHA256"]
        ].to_dict("records"),
    }

    path = OUTPUT / "model_selection.json"

    if path.exists():

        previous = json.loads(
            path.read_text(encoding="utf-8")
        )

        if previous != selection:

            raise RuntimeError(
                "Locked experiment inputs changed."
            )

    else:

        write_json(path, selection)

    print("\nFinal model selection: LOCKED")
    print("Selected model: Tuned Random Forest")
    print("No further model selection permitted.")


# ==========================================================
# LOAD FINAL TEST DATA
# ==========================================================

def load_final_test():

    df = pd.read_csv(
        ROOT / "data" / "H2.csv"
    )

    splits = pd.read_csv(
        OUT / "splits" / "split_assignments.csv"
    )

    assert len(df) == len(splits) == 79330

    np.testing.assert_array_equal(
        splits["OriginalRowIndex"].to_numpy(),
        np.arange(len(df)),
    )

    assert set(splits["Partition"]) == {
        "Train", "Validation", "Test"
    }

    # Verify that identical original records
    # cannot occur across the three partitions.

    group_ids = pd.util.hash_pandas_object(
        df, index=False
    )

    groups = {}

    for partition in ["Train", "Validation", "Test"]:

        mask = splits["Partition"].eq(partition)

        groups[partition] = set(
            group_ids.loc[mask]
        )

    assert groups["Train"].isdisjoint(
        groups["Validation"]
    )

    assert groups["Train"].isdisjoint(
        groups["Test"]
    )

    assert groups["Validation"].isdisjoint(
        groups["Test"]
    )

    print("\nFull-record group overlap: ZERO")

    test = df.loc[
        splits["Partition"].eq("Test")
    ].copy()

    original_count = len(test)

    assert original_count == 11333

    # Apply the previously fixed eligibility rule.
    # Do not invent new test-specific filters.

    zero_guests = test[
        ["Adults", "Children", "Babies"]
    ].sum(
        axis=1, min_count=3
    ).eq(0)

    zero_nights = test[
        ["StaysInWeekendNights", "StaysInWeekNights"]
    ].sum(
        axis=1, min_count=2
    ).eq(0)

    excluded = zero_guests | zero_nights

    audit = {
        "OriginalTestRows": original_count,
        "ZeroGuests": int(zero_guests.sum()),
        "ZeroNights": int(zero_nights.sum()),
        "Both": int(
            (zero_guests & zero_nights).sum()
        ),
        "ExcludedRows": int(excluded.sum()),
        "EligibleTestRows": int((~excluded).sum()),
        "FullRecordGroupOverlap": 0,
    }

    test = test.loc[~excluded].copy()

    actual = test["ADR"].copy()

    assert np.isfinite(actual.to_numpy()).all()

    # Original Milestone 1 feature policy.

    X_original = test[
        list(EXPECTED["regression"])
    ].copy()

    # Reproduce the original Agent ID handling.

    raw_ids = pd.read_csv(
        ROOT / "data" / "H2.csv",
        usecols=["Agent"],
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    raw = X_original.join(
        raw_ids.loc[X_original.index]
    )

    X_optimized = prepare_features(
        "regression", raw
    )

    assert X_original.shape[1] == 16

    assert X_optimized.shape[1] == 17

    np.testing.assert_array_equal(
        X_original.index,
        X_optimized.index,
    )

    pd.DataFrame([audit]).to_csv(
        OUTPUT / "test_data_audit.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL TEST DATA")
    print("=" * 65)

    for key, value in audit.items():

        print(f"{key}: {value}")

    return X_original, X_optimized, actual


# ==========================================================
# EVALUATE ONE FIXED MODEL
# ==========================================================

def evaluate_model(
    entry,
    verified,
    X_original,
    X_optimized,
    actual,
):

    key, name, path, policy, _ = entry

    print("\n" + "-" * 65)
    print(f"FINAL TEST: {name}", flush=True)

    record = verified.loc[
        verified["ModelID"].eq(key)
    ].iloc[0]

    assert sha256_file(path) == record["SHA256"]

    pipeline = joblib.load(path)

    X = (
        X_original
        if policy == "original"
        else X_optimized
    )

    assert list(pipeline.feature_names_in_) == list(X.columns)

    # Prediction only. No fit or fit_transform.

    start = time.perf_counter()

    prediction = pipeline.predict(X)

    prediction_seconds = (
        time.perf_counter() - start
    )

    metrics = calculate_metrics(actual, prediction)

    predictions = pd.DataFrame({
        "OriginalRowIndex": X.index,
        "ActualADR": actual.to_numpy(),
        "PredictedADR": prediction,
        "Error": prediction - actual.to_numpy(),
        "AbsoluteError": np.abs(
            prediction - actual.to_numpy()
        ),
    })

    destination = OUTPUT / "predictions"

    destination.mkdir(
        parents=True, exist_ok=True
    )

    predictions.to_csv(
        destination / f"{key}_test_predictions.csv",
        index=False,
    )

    result = {
        "ModelID": key,
        "Model": name,
        "Selected": key == SELECTED,
        "FeaturePolicy": policy,
        "TestRows": len(X),
        "InputFeatures": X.shape[1],
        "PreparedFeatures": record["PreparedFeatures"],
        "ValidationMAE": record["ValidationMAE"],
        "ValidationRMSE": record["ValidationRMSE"],
        "ValidationR2": record["ValidationR2"],
        "PredictionSeconds": prediction_seconds,
        **metrics,
    }

    result["MAEChangePct"] = 100 * (
        result["MAE"] - result["ValidationMAE"]
    ) / result["ValidationMAE"]

    print(f"Test MAE: {metrics['MAE']:.4f}")
    print(f"Test RMSE: {metrics['RMSE']:.4f}")
    print(f"Test R2: {metrics['R2']:.4f}")

    print(
        "Selected deployment model:",
        key == SELECTED,
    )

    del pipeline

    return result


# ==========================================================
# SELECTED MODEL ERROR ANALYSIS
# ==========================================================

def error_analysis():

    predictions = pd.read_csv(
        OUTPUT / "predictions"
        / f"{SELECTED}_test_predictions.csv"
    )

    predictions["ADRRange"] = pd.cut(
        predictions["ActualADR"],
        bins=[
            -np.inf, 50, 100, 150,
            200, 300, np.inf
        ],
        labels=[
            "Below 50",
            "50-100",
            "100-150",
            "150-200",
            "200-300",
            "300+",
        ],
        right=False,
    )

    rows = []

    for band, group in predictions.groupby(
        "ADRRange", observed=True
    ):

        rows.append({
            "ADRRange": str(band),
            "Rows": len(group),
            "MAE": group["AbsoluteError"].mean(),
            "RMSE": np.sqrt(
                np.mean(group["Error"] ** 2)
            ),
            "Bias": group["Error"].mean(),
            "MaximumAbsoluteError": (
                group["AbsoluteError"].max()
            ),
        })

    pd.DataFrame(rows).to_csv(
        OUTPUT / "error_analysis.csv",
        index=False,
    )

    predictions.nlargest(
        50, "AbsoluteError"
    ).to_csv(
        OUTPUT / "largest_test_errors.csv",
        index=False,
    )


# ==========================================================
# GRAPHS
# ==========================================================

def generate_figures(results):

    folder = OUTPUT / "figures"

    folder.mkdir(
        parents=True, exist_ok=True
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

    # Three model comparison charts.

    for metric in ["MAE", "RMSE", "R2"]:

        ordered = results.sort_values(
            metric,
            ascending=(metric == "R2"),
        )

        fig, ax = plt.subplots(
            figsize=(11, 8)
        )

        colors = [
            "#16865B" if selected
            else "#3979C5"
            for selected in ordered["Selected"]
        ]

        bars = ax.barh(
            ordered["Model"],
            ordered[metric],
            color=colors,
        )

        ax.bar_label(
            bars, fmt="%.4f", padding=3
        )

        ax.set_title(
            f"Final Test: {metric}"
        )

        ax.set_xlabel(metric)

        ax.margins(x=0.17)

        save(
            fig,
            f"test_{metric.lower()}_comparison.png",
        )

    # Validation versus test MAE.

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    positions = np.arange(len(results))

    ax.barh(
        positions - 0.18,
        results["ValidationMAE"],
        height=0.36,
        label="Validation",
        color="#94A3B8",
    )

    ax.barh(
        positions + 0.18,
        results["MAE"],
        height=0.36,
        label="Final test",
        color="#3979C5",
    )

    ax.set_yticks(
        positions,
        results["Model"],
    )

    ax.set_xlabel("MAE")
    ax.set_title("Validation versus Final Test MAE")
    ax.legend()

    save(fig, "validation_vs_test_mae.png")

    # Selected Random Forest predictions.

    p = pd.read_csv(
        OUTPUT / "predictions"
        / f"{SELECTED}_test_predictions.csv"
    )

    actual = p["ActualADR"]

    predicted = p["PredictedADR"]

    low = min(actual.min(), predicted.min())

    high = max(actual.max(), predicted.max())

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.scatter(
        actual,
        predicted,
        s=10,
        alpha=0.3,
        color="#3979C5",
    )

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--",
        color="#D97706",
        label="Perfect prediction",
    )

    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")

    ax.set_title(
        "Selected Random Forest: Actual vs Predicted"
    )

    ax.legend()

    save(fig, "selected_actual_vs_predicted.png")

    # Residual distribution.

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.hist(
        p["Error"],
        bins=60,
        color="#3979C5",
        edgecolor="white",
    )

    ax.axvline(
        0,
        color="#D97706",
        linestyle="--",
    )

    ax.set_xlabel("Prediction minus Actual ADR")
    ax.set_ylabel("Count")
    ax.set_title("Selected Random Forest: Test Residuals")

    save(fig, "selected_residual_distribution.png")

    # Error by ADR range.

    bands = pd.read_csv(
        OUTPUT / "error_analysis.csv"
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        bands["ADRRange"],
        bands["MAE"],
        color="#3979C5",
    )

    ax.bar_label(
        bars, fmt="%.2f", padding=3
    )

    ax.set_ylabel("MAE")
    ax.set_title("Selected Random Forest: MAE by ADR Range")

    ax.margins(y=0.15)

    save(fig, "selected_mae_by_adr_range.png")

    print("\nGenerated 7 final test graphs.")


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 65)
    print("FINAL REGRESSION TEST EVALUATION")
    print("=" * 65)

    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    completed = OUTPUT / "evaluation_complete.json"

    if completed.exists():

        print("Final test evaluation already completed.")

        saved = pd.read_csv(
            OUTPUT / "test_metrics.csv"
        )

        print(
            saved[
                ["Model", "MAE", "RMSE", "R2", "Selected"]
            ].round(4).to_string(index=False)
        )

        return

    # Verify all models before accessing test outcomes.

    verified = verify_models()

    verified.to_csv(
        OUTPUT / "model_verification.csv",
        index=False,
    )

    # Freeze model selection before evaluating test data.

    lock_selection(verified)

    X_original, X_optimized, actual = (
        load_final_test()
    )

    rows = []

    for entry in MODELS:

        result = evaluate_model(
            entry,
            verified,
            X_original,
            X_optimized,
            actual,
        )

        rows.append(result)

        pd.DataFrame(rows).to_csv(
            OUTPUT / "test_metrics_partial.csv",
            index=False,
        )

    results = pd.DataFrame(rows)

    assert len(results) == 13

    assert results["Selected"].sum() == 1

    assert results["TestRows"].nunique() == 1

    results.to_csv(
        OUTPUT / "test_metrics.csv",
        index=False,
    )

    selected = results.loc[
        results["ModelID"].eq(SELECTED)
    ]

    selected.to_csv(
        OUTPUT / "selected_model_test_metrics.csv",
        index=False,
    )

    error_analysis()

    generate_figures(results)

    print("\n" + "=" * 80)
    print("FINAL REGRESSION TEST COMPARISON")
    print("=" * 80)

    columns = [
        "Model",
        "ValidationMAE",
        "MAE",
        "RMSE",
        "R2",
        "Selected",
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SELECTED MODEL: TUNED RANDOM FOREST")
    print("=" * 65)

    print(
        selected[
            [
                "TestRows",
                "MAE",
                "RMSE",
                "R2",
                "Bias",
                "MAEChangePct",
            ]
        ].round(4).to_string(index=False)
    )

    write_json(
        completed,
        {
            "completed": True,
            "models_evaluated": 13,
            "selected_model": SELECTED,
            "eligible_test_rows": len(actual),
            "models_retrained": False,
            "test_used_for_selection": False,
        },
    )

    partial = OUTPUT / "test_metrics_partial.csv"

    if partial.exists():

        partial.unlink()

    print(f"\nOutputs: {OUTPUT}")

    print("\nExisting models preserved.")
    print("No retraining performed.")
    print("No hyperparameter changes.")
    print("Final model selection unchanged.")
    print("FINAL TEST EVALUATION COMPLETE.")


if __name__ == "__main__":

    with threadpool_limits(limits=4):

        main()
