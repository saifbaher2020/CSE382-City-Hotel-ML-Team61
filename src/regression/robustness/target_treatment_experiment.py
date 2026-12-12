
"""Random Forest robustness experiments using development data only."""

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

from sklearn.ensemble import RandomForestRegressor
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
    make_optimized_pipeline,
)


# ==========================================================
# PATHS
# ==========================================================

REG = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

OUTPUT = (
    REG / "robustness"
    / "target_treatment"
)

REFERENCE = (
    REG / "tuning" / "random_forest"
)

REFERENCE_MODEL = (
    REFERENCE / "rf_optuna_pipeline.joblib"
)

OUTLIER_INDEX = 8455

OUTLIER_ADR = 5400.0


# ==========================================================
# ORIGINAL HYPERPARAMETERS
# ==========================================================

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
# EXPERIMENT CONFIGURATIONS
# ==========================================================

EXPERIMENTS = [
    {
        "id": "original",
        "name": "Original ADR",
        "treatment": "original",
    },
    {
        "id": "log_target",
        "name": "Log Target",
        "treatment": "log",
    },
    {
        "id": "cap_99",
        "name": "Cap 99%",
        "treatment": "cap",
        "quantile": 0.99,
    },
    {
        "id": "cap_999",
        "name": "Cap 99.9%",
        "treatment": "cap",
        "quantile": 0.999,
    },
    {
        "id": "exclude_5400",
        "name": "Exclude ADR 5400",
        "treatment": "exclude",
    },
    {
        "id": "regularized",
        "name": "Regularized RF",
        "treatment": "original",
        "overrides": {
            "max_depth": 25,
            "min_samples_leaf": 5,
            "min_samples_split": 10,
        },
    },
]


# ==========================================================
# UTILITIES
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def write_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    assert np.isfinite(predicted).all()

    errors = predicted - actual

    absolute = np.abs(errors)

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "R2": float(
            r2_score(actual, predicted)
        ),
        "Bias": float(np.mean(errors)),
        "MedianAbsoluteError": float(
            np.median(absolute)
        ),
        "P95AbsoluteError": float(
            np.percentile(absolute, 95)
        ),
        "P99AbsoluteError": float(
            np.percentile(absolute, 99)
        ),
        "MaximumAbsoluteError": float(
            absolute.max()
        ),
        "MaximumPrediction": float(
            predicted.max()
        ),
        "ErrorsAbove100": int(
            np.sum(absolute > 100)
        ),
        "ErrorsAbove500": int(
            np.sum(absolute > 500)
        ),
        "NegativePredictions": int(
            np.sum(predicted < 0)
        ),
        "Within10PctOfRows": float(
            100 * np.mean(absolute <= 10)
        ),
    }


# ==========================================================
# EXPERIMENT INTEGRITY
# ==========================================================

def verify_manifest():

    import sklearn

    files = [
        ROOT / "data" / "H2.csv",
        ROOT / "outputs" / "splits"
        / "split_assignments.csv",
        ROOT / "outputs" / "audit"
        / "modeling_eligibility.csv",
        ROOT / "outputs" / "audit"
        / "final_feature_policy"
        / "regression_features.txt",
        ROOT / "src" / "preprocessing"
        / "modeling_pipeline.py",
        ROOT / "src" / "preprocessing"
        / "optimized_pipeline.py",
        ROOT / "src" / "preprocessing"
        / "preprocessor.py",
        REFERENCE_MODEL,
        REFERENCE / "validation_metrics.csv",
        REFERENCE / "validation_predictions.csv",
        Path(__file__).resolve(),
    ]

    manifest = {
        "files": {
            str(path.relative_to(ROOT)):
            sha256_file(path)
            for path in files
        },
        "experiments": EXPERIMENTS,
        "base_hyperparameters": RF_PARAMS,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "evaluation_scope": "development only",
        "independent_test_already_evaluated": True,
    }

    path = OUTPUT / "manifest.json"

    if path.exists():

        previous = json.loads(
            path.read_text(encoding="utf-8")
        )

        if previous != manifest:

            raise RuntimeError(
                "Experiment inputs changed. "
                "Preserve existing results before "
                "starting another experiment."
            )

    else:

        write_json(path, manifest)

    print("Experiment manifest: VERIFIED")


# ==========================================================
# PREPARE TRAINING TARGET
# ==========================================================

def prepare_training_data(X, y, experiment):

    X_fit = X.copy()

    y_fit = y.copy()

    treatment = experiment["treatment"]

    cap = None

    affected = 0

    removed = 0

    if treatment == "cap":

        quantile = experiment["quantile"]

        # The threshold comes only from the
        # training targets supplied to this function.

        cap = float(
            y_fit.quantile(quantile)
        )

        affected = int(
            (y_fit > cap).sum()
        )

        y_fit = y_fit.clip(
            upper=cap
        )

    elif treatment == "exclude":

        mask = (
            (X_fit.index == OUTLIER_INDEX)
            & y_fit.eq(OUTLIER_ADR).to_numpy()
        )

        removed = int(mask.sum())

        X_fit = X_fit.loc[~mask].copy()

        y_fit = y_fit.loc[~mask].copy()

        affected = removed

    elif treatment in ["original", "log"]:

        pass

    else:

        raise ValueError(
            f"Unknown treatment: {treatment}"
        )

    assert X_fit.index.equals(y_fit.index)

    information = {
        "TrainingRows": len(X_fit),
        "RemovedRows": removed,
        "ModifiedTargetRows": affected,
        "CapThreshold": cap,
        "MaximumTrainingADR": float(
            y_fit.max()
        ),
        "LogTarget": treatment == "log",
    }

    return X_fit, y_fit, information


# ==========================================================
# REUSE ORIGINAL TUNED RANDOM FOREST
# ==========================================================

def evaluate_reference(X, y, V, vy):

    print("\n" + "=" * 65)
    print("ORIGINAL RANDOM FOREST REFERENCE")
    print("=" * 65)

    pipeline = joblib.load(REFERENCE_MODEL)

    model = pipeline.named_steps["model"]

    for key, expected in RF_PARAMS.items():

        assert model.get_params()[key] == expected

    assert "reducer" not in pipeline.named_steps

    assert list(pipeline.feature_names_in_) == list(X.columns)

    prediction = pipeline.predict(V)

    saved = pd.read_csv(
        REFERENCE / "validation_predictions.csv"
    )

    np.testing.assert_array_equal(
        V.index.to_numpy(),
        saved["OriginalRowIndex"].to_numpy(),
    )

    np.testing.assert_allclose(
        vy.to_numpy(),
        saved["ActualADR"].to_numpy(),
    )

    np.testing.assert_allclose(
        prediction,
        saved["PredictedADR"].to_numpy(),
        rtol=1e-5,
        atol=1e-5,
    )

    recorded = pd.read_csv(
        REFERENCE / "validation_metrics.csv"
    ).iloc[0]

    metrics = calculate_metrics(
        vy, prediction
    )

    np.testing.assert_allclose(
        metrics["MAE"],
        8.0220,
        rtol=0,
        atol=0.0002,
    )

    result = {
        "ExperimentID": "original",
        "Experiment": "Original ADR",
        "Treatment": "original",
        "TrainingRows": len(X),
        "ValidationRows": len(V),
        "RemovedRows": 0,
        "ModifiedTargetRows": 0,
        "CapThreshold": None,
        "MaximumTrainingADR": float(y.max()),
        "LogTarget": False,
        "TrainingSeconds": float(
            recorded["TrainingSeconds"]
        ),
        "Source": "Existing tuned RF",
        **metrics,
    }

    print(f"MAE: {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"R2: {metrics['R2']:.4f}")

    print("Reference verification: PASSED")

    del pipeline

    return result


# ==========================================================
# LOAD COMPLETED EXPERIMENT
# ==========================================================

def load_completed(experiment, V, vy):

    folder = OUTPUT / experiment["id"]

    model_path = folder / "pipeline.joblib"

    metrics_path = folder / "metrics.csv"

    config_path = folder / "config.json"

    predictions_path = (
        folder / "validation_predictions.csv"
    )

    required = [
        model_path,
        metrics_path,
        config_path,
        predictions_path,
    ]

    if not any(path.exists() for path in required):

        return None

    if not all(path.exists() for path in required):

        raise RuntimeError(
            f"Incomplete experiment: {folder}. "
            "Inspect the folder before continuing."
        )

    print(
        f"\nReusing: {experiment['name']}"
    )

    config = json.loads(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    assert config["experiment"] == experiment

    assert config["model_sha256"] == sha256_file(
        model_path
    )

    pipeline = joblib.load(model_path)

    prediction = pipeline.predict(V)

    saved = pd.read_csv(predictions_path)

    np.testing.assert_array_equal(
        V.index.to_numpy(),
        saved["OriginalRowIndex"].to_numpy(),
    )

    np.testing.assert_allclose(
        vy.to_numpy(),
        saved["ActualADR"].to_numpy(),
    )

    np.testing.assert_allclose(
        prediction,
        saved["PredictedADR"].to_numpy(),
        rtol=1e-5,
        atol=1e-5,
    )

    calculated = calculate_metrics(
        vy, prediction
    )

    result = pd.read_csv(
        metrics_path
    ).iloc[0].to_dict()

    for key, value in calculated.items():

        np.testing.assert_allclose(
            value,
            result[key],
            rtol=1e-5,
            atol=1e-5,
        )

    result["Source"] = "Reused verified experiment"

    print(
        f"MAE: {calculated['MAE']:.4f}"
    )

    print("Existing pipeline verification: PASSED")

    del pipeline

    return result


# ==========================================================
# TRAIN ONE ROBUSTNESS CONFIGURATION
# ==========================================================

def train_experiment(experiment, X, y, V, vy):

    folder = OUTPUT / experiment["id"]

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 65)

    print(
        f"EXPERIMENT: {experiment['name']}"
    )

    print("=" * 65)

    X_fit, y_fit, information = (
        prepare_training_data(
            X, y, experiment
        )
    )

    params = RF_PARAMS.copy()

    params.update(
        experiment.get("overrides", {})
    )

    for key, value in information.items():

        print(f"{key}: {value}")

    model = RandomForestRegressor(
        **params,
        verbose=1,
    )

    pipeline = make_optimized_pipeline(
        task="regression",
        model=model,
        reducer=None,
        dense=False,
        log_target=information["LogTarget"],
    )

    print("\nTraining pipeline...", flush=True)

    start = time.perf_counter()

    pipeline.fit(X_fit, y_fit)

    elapsed = time.perf_counter() - start

    # Disable verbose output after training.

    fitted = pipeline.named_steps["model"]

    if information["LogTarget"]:

        fitted.regressor_.set_params(
            verbose=0
        )

        fitted.regressor.set_params(
            verbose=0
        )

    else:

        fitted.set_params(verbose=0)

    # Validation targets remain completely unchanged.

    prediction = pipeline.predict(V)

    metrics = calculate_metrics(
        vy, prediction
    )

    result = {
        "ExperimentID": experiment["id"],
        "Experiment": experiment["name"],
        "Treatment": experiment["treatment"],
        **information,
        "ValidationRows": len(V),
        "TrainingSeconds": elapsed,
        "Source": "New robustness experiment",
        **metrics,
    }

    # Save fitted pipeline.

    model_path = folder / "pipeline.joblib"

    joblib.dump(
        pipeline,
        model_path,
        compress=3,
    )

    reloaded = joblib.load(model_path)

    np.testing.assert_allclose(
        prediction,
        reloaded.predict(V),
        rtol=1e-8,
        atol=1e-8,
    )

    # Save predictions.

    pd.DataFrame({
        "OriginalRowIndex": V.index,
        "ActualADR": vy.to_numpy(),
        "PredictedADR": prediction,
        "Error": (
            prediction - vy.to_numpy()
        ),
        "AbsoluteError": np.abs(
            prediction - vy.to_numpy()
        ),
    }).to_csv(
        folder / "validation_predictions.csv",
        index=False,
    )

    # Save metrics.

    pd.DataFrame([result]).to_csv(
        folder / "metrics.csv",
        index=False,
    )

    # Save configuration.

    write_json(
        folder / "config.json",
        {
            "experiment": experiment,
            "hyperparameters": params,
            "training_target_information": information,
            "validation_targets_modified": False,
            "pca_enabled": False,
            "test_evaluated_in_this_experiment": False,
            "model_sha256": sha256_file(
                model_path
            ),
        },
    )

    print("\nValidation results:")

    for key, value in metrics.items():

        print(f"{key}: {value:.4f}")

    print(f"Training time: {elapsed:.3f} s")

    print("Saved pipeline verification: PASSED")

    del reloaded
    del pipeline

    return result


# ==========================================================
# TRAINING TARGET STATISTICS
# ==========================================================

def save_target_statistics(y):

    quantiles = [
        0.50,
        0.90,
        0.95,
        0.99,
        0.999,
        0.9999,
        1.0,
    ]

    rows = []

    for q in quantiles:

        threshold = float(y.quantile(q))

        rows.append({
            "Quantile": q,
            "ADR": threshold,
            "RowsAboveThreshold": int(
                (y > threshold).sum()
            ),
        })

    table = pd.DataFrame(rows)

    table.to_csv(
        OUTPUT / "training_target_quantiles.csv",
        index=False,
    )

    print("\nTRAINING ADR QUANTILES")

    print(
        table.round(4).to_string(index=False)
    )


# ==========================================================
# COMPARISON GRAPHS
# ==========================================================

def generate_figures(results):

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

    plots = {
        "MAE": "Validation MAE",
        "RMSE": "Validation RMSE",
        "R2": "Validation R2",
        "MedianAbsoluteError": "Median Absolute Error",
        "P95AbsoluteError": "95th Percentile Error",
        "P99AbsoluteError": "99th Percentile Error",
        "MaximumAbsoluteError": "Maximum Absolute Error",
        "MaximumPrediction": "Maximum Predicted ADR",
        "TrainingSeconds": "Training Time (seconds)",
        "ErrorsAbove100": "Number of Errors Above 100",
    }

    for metric, title in plots.items():

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        values = results[metric]

        colors = [
            "#64748B" if key == "original"
            else "#3979C5"
            for key in results["ExperimentID"]
        ]

        bars = ax.bar(
            results["Experiment"],
            values,
            color=colors,
        )

        ax.bar_label(
            bars,
            fmt="%.4g",
            padding=4,
        )

        ax.set_title(title)

        ax.set_ylabel(metric)

        ax.tick_params(
            axis="x",
            rotation=20,
        )

        ax.margins(y=0.17)

        fig.tight_layout()

        fig.savefig(
            folder / f"{metric.lower()}.png",
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

    # Accuracy versus robustness.

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for row in results.itertuples():

        ax.scatter(
            row.MAE,
            row.RMSE,
            s=80,
        )

        ax.annotate(
            row.Experiment,
            (row.MAE, row.RMSE),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xlabel("Validation MAE")

    ax.set_ylabel("Validation RMSE")

    ax.set_title(
        "Accuracy and Robustness Comparison"
    )

    fig.tight_layout()

    fig.savefig(
        folder / "mae_vs_rmse.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nGenerated {len(plots) + 1} graphs."
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 65)
    print("RANDOM FOREST TARGET ROBUSTNESS EXPERIMENT")
    print("=" * 65)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    verify_manifest()

    reference_hash = sha256_file(
        REFERENCE_MODEL
    )

    X, y, V, vy, groups = (
        load_optimized_development(
            "regression"
        )
    )

    assert X.shape == (56354, 17)

    assert V.shape == (11284, 17)

    assert OUTLIER_INDEX in y.index

    assert y.loc[OUTLIER_INDEX] == OUTLIER_ADR

    assert int(y.eq(OUTLIER_ADR).sum()) == 1

    print(f"Training shape: {X.shape}")

    print(f"Validation shape: {V.shape}")

    print(
        f"Maximum training ADR: {y.max()}"
    )

    save_target_statistics(y)

    results = [
        evaluate_reference(X, y, V, vy)
    ]

    for experiment in EXPERIMENTS[1:]:

        existing = load_completed(
            experiment, V, vy
        )

        if existing is not None:

            result = existing

        else:

            result = train_experiment(
                experiment,
                X, y, V, vy,
            )

        results.append(result)

        pd.DataFrame(results).to_csv(
            OUTPUT / "comparison_partial.csv",
            index=False,
        )

    results = pd.DataFrame(results)

    assert len(results) == 6

    baseline = results.loc[
        results["ExperimentID"].eq(
            "original"
        )
    ].iloc[0]

    results["MAEReductionPct"] = (
        100 * (
            baseline["MAE"] - results["MAE"]
        ) / baseline["MAE"]
    )

    results["RMSEReductionPct"] = (
        100 * (
            baseline["RMSE"] - results["RMSE"]
        ) / baseline["RMSE"]
    )

    results.to_csv(
        OUTPUT / "comparison.csv",
        index=False,
    )

    generate_figures(results)

    assert sha256_file(
        REFERENCE_MODEL
    ) == reference_hash

    partial = OUTPUT / "comparison_partial.csv"

    if partial.exists():

        partial.unlink()

    columns = [
        "Experiment",
        "TrainingRows",
        "ModifiedTargetRows",
        "CapThreshold",
        "MAE",
        "RMSE",
        "R2",
        "P95AbsoluteError",
        "MaximumAbsoluteError",
        "TrainingSeconds",
    ]

    print("\n" + "=" * 80)
    print("FINAL ROBUSTNESS VALIDATION COMPARISON")
    print("=" * 80)

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    best_mae = results.loc[
        results["MAE"].idxmin()
    ]

    best_rmse = results.loc[
        results["RMSE"].idxmin()
    ]

    print(
        "\nLowest validation MAE:",
        best_mae["Experiment"],
    )

    print(
        "Lowest validation RMSE:",
        best_rmse["Experiment"],
    )

    print(f"\nOutputs: {OUTPUT}")

    print("\nOriginal dataset preserved.")
    print("Original tuned Random Forest preserved.")
    print("Original final test results preserved.")
    print("Validation targets unchanged.")
    print("No new final test evaluation.")
    print("Grouped robustness CV remains pending.")
    print("ROBUSTNESS EXPERIMENTS COMPLETE.")


if __name__ == "__main__":

    with threadpool_limits(limits=4):

        main()
