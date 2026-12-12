
import sys
import argparse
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

# Bnesta5dem nafs preprocessing el adeem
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

MODEL_PATH = (
    BASE / "tuning" / "random_forest"
    / "rf_optuna_pipeline.joblib"
)

OUT = (
    BASE / "robustness" / "robust_rf_training"
)

# El parameters el asliya
# Han8ayar criterion w min_samples_leaf bas

RF_PARAMS = {
    "max_depth": None,
    "min_samples_split": 2,
    "max_features": 0.6,
    "random_state": 42,
    "n_jobs": 8,
}

CONFIGURATIONS = [
    {
        "Name": "Original_RF",
        "Criterion": "squared_error",
        "Leaf": 1,
        "Trees": 300,
        "Existing": True,
    },
    {
        "Name": "RF_Leaf_2",
        "Criterion": "squared_error",
        "Leaf": 2,
        "Trees": 300,
        "Existing": False,
    },
    {
        "Name": "RF_Leaf_5",
        "Criterion": "squared_error",
        "Leaf": 5,
        "Trees": 300,
        "Existing": False,
    },
]

PILOT_CONFIGURATIONS = [
    {
        "Name": "Squared_Error_Pilot",
        "Criterion": "squared_error",
        "Leaf": 5,
        "Trees": 5,
        "Existing": False,
    },
    {
        "Name": "Absolute_Error_Pilot",
        "Criterion": "absolute_error",
        "Leaf": 5,
        "Trees": 5,
        "Existing": False,
    },
]


# ==================================================
# 2. CALCULATE METRICS
# ==================================================

def calculate_metrics(actual, predicted):

    error = predicted - actual

    abs_error = np.abs(error)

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
            abs_error
        ),

        "P95AbsoluteError": np.percentile(
            abs_error, 95
        ),

        "P99AbsoluteError": np.percentile(
            abs_error, 99
        ),

        "MaximumAbsoluteError": abs_error.max(),

        "MaximumPrediction": predicted.max(),

        "ErrorsAbove100": int(
            (abs_error > 100).sum()
        ),

        "ErrorsAbove500": int(
            (abs_error > 500).sum()
        ),
    }


# ==================================================
# 3. EXTRACT TREE PREDICTIONS
# ==================================================

def predict_trees(pipeline, X):

    # Bna5od prediction kol tree lwa7daha

    prepared = pipeline.named_steps[
        "preprocessor"
    ].transform(X)

    forest = pipeline.named_steps["model"]

    values = np.column_stack([
        tree.predict(prepared)

        for tree in forest.estimators_
    ])

    assert np.isfinite(values).all()

    mean = values.mean(axis=1)

    median = np.median(
        values,
        axis=1,
    )

    # Bnet2aked en el mean sa7

    np.testing.assert_allclose(
        mean,
        pipeline.predict(X),
        rtol=1e-9,
        atol=1e-7,
    )

    return mean, median, values


# ==================================================
# 4. MAIN EXPERIMENT
# ==================================================

def main(pilot=False):

    destination = OUT / (
        "criterion_pilot"
        if pilot
        else "leaf_screening"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    configs = (
        PILOT_CONFIGURATIONS
        if pilot
        else CONFIGURATIONS
    )

    print("=" * 65)
    print("ROBUST RANDOM FOREST TRAINING")
    print("=" * 65)

    # Nafs el training wel validation
    # Men 8eer ma n8ayar ay ADR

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

    assert not set(X.index).intersection(
        V.index
    )

    print("Training rows:", len(X))
    print("Validation rows:", len(V))
    print("Input features:", X.shape[1])
    print("ADR 5400: RETAINED")
    print("Target modification: DISABLED")
    print("Test evaluation: DISABLED")
    print("Criterion pilot:", pilot)

    actual = vy.to_numpy(dtype=float)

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

    for config in configs:

        name = config["Name"]

        print("\n" + "=" * 65)
        print(name)
        print("=" * 65)

        print("Criterion:", config["Criterion"])
        print("Minimum leaf:", config["Leaf"])
        print("Number of trees:", config["Trees"])

        model_folder = destination / name

        model_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        if config["Existing"]:

            # El model el asli mawgood
            # Mesh me7tageen netraino tany

            pipeline = joblib.load(
                MODEL_PATH
            )

            training_seconds = np.nan

            print("Existing model loaded.")

        else:

            # Bnetrain el model bel settings el gedida

            model = RandomForestRegressor(
                **RF_PARAMS,

                n_estimators=config["Trees"],

                criterion=config["Criterion"],

                min_samples_leaf=config["Leaf"],

                verbose=1,
            )

            pipeline = make_optimized_pipeline(
                "regression",
                model,
                log_target=False,
            )

            print(
                "\nTraining started...",
                flush=True,
            )

            start = perf_counter()

            pipeline.fit(X, y)

            training_seconds = (
                perf_counter() - start
            )

            print(
                f"Training complete: "
                f"{training_seconds:.2f} seconds"
            )

        # Verification lel model settings

        forest = pipeline.named_steps["model"]

        assert isinstance(
            forest,
            RandomForestRegressor,
        )

        assert len(
            forest.estimators_
        ) == config["Trees"]

        assert (
            forest.criterion
            == config["Criterion"]
        )

        assert (
            forest.min_samples_leaf
            == config["Leaf"]
        )

        for key, value in RF_PARAMS.items():

            assert (
                forest.get_params()[key] == value
            ), key

        # Bne7seb el mean wel median
        # Mn nafs el trained trees

        start = perf_counter()

        mean, median, tree_values = (
            predict_trees(
                pipeline,
                V,
            )
        )

        extraction_seconds = (
            perf_counter() - start
        )

        if config["Existing"]:

            assert abs(
                mean_absolute_error(
                    actual, mean
                ) - 8.0219675
            ) < 0.0002

            assert abs(
                mean_absolute_error(
                    actual, median
                ) - 6.5462
            ) < 0.0002

            print(
                "Original model verification: PASSED"
            )

        extreme_counts = np.isclose(
            tree_values,
            5400,
            rtol=0,
            atol=1e-8,
        ).sum(axis=1)

        predictions = pd.DataFrame({
            "OriginalRowIndex": V.index,

            "ActualADR": actual,

            "Mean": mean,

            "Median": median,

            "MaximumTreePrediction": (
                tree_values.max(axis=1)
            ),

            "TreesPredicting5400": extreme_counts,
        })

        predictions.to_csv(
            model_folder / "validation_predictions.csv",
            index=False,
        )

        for aggregation, predicted in [
            ("Mean", mean),
            ("Median", median),
        ]:

            row = {
                "Model": name,

                "Criterion": config["Criterion"],

                "MinSamplesLeaf": config["Leaf"],

                "Trees": config["Trees"],

                "Aggregation": aggregation,

                "TrainingSeconds": training_seconds,

                "SharedExtractionAndCheckSeconds": (
                    extraction_seconds
                ),

                "AffectedBookings": int(
                    (extreme_counts > 0).sum()
                ),

                "MaximumExtremeTrees": int(
                    extreme_counts.max()
                ),

                "TotalTreeNodes": sum(
                    tree.tree_.node_count

                    for tree in forest.estimators_
                ),
            }

            row.update(
                calculate_metrics(
                    actual,
                    predicted,
                )
            )

            results.append(row)

            print(
                f"{aggregation:8s} | "
                f"MAE {row['MAE']:.4f} | "
                f"RMSE {row['RMSE']:.4f} | "
                f"R2 {row['R2']:.4f}"
            )

            # Accuracy fel ADR ranges

            for label, lower, upper in bands:

                mask = (
                    (actual >= lower)
                    & (actual < upper)
                )

                if not mask.any():
                    continue

                band_results.append({
                    "Model": name,

                    "Aggregation": aggregation,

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

        # Save el models el gedida bas

        if not config["Existing"]:

            path = (
                model_folder
                / "pipeline.joblib"
            )

            joblib.dump(
                pipeline,
                path,
                compress=3,
            )

            # Bnet2aked en el saved model sha8al

            reloaded = joblib.load(path)

            np.testing.assert_allclose(
                reloaded.predict(V.iloc[:20]),
                mean[:20],
                rtol=1e-9,
                atol=1e-7,
            )

            del reloaded

            print(
                "Saved model verification: PASSED"
            )

        # Bne7faz el results ba3d kol model

        pd.DataFrame(results).to_csv(
            destination / "comparison.csv",
            index=False,
        )

        pd.DataFrame(band_results).to_csv(
            destination / "performance_by_adr_range.csv",
            index=False,
        )

        del pipeline
        del forest
        del tree_values

        if not config["Existing"]:
            del model

    # ==============================================
    # 5. FINAL COMPARISON
    # ==============================================

    comparison = pd.DataFrame(results)

    comparison["Configuration"] = (
        comparison["Model"]
        + " - "
        + comparison["Aggregation"]
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    if not pilot:

        baseline = comparison.loc[
            (comparison["Model"] == "Original_RF")
            & (comparison["Aggregation"] == "Median"),
            "MAE",
        ].iloc[0]

        comparison["MAEImprovementVsOriginalMedianPct"] = (
            100 * (
                baseline - comparison["MAE"]
            ) / baseline
        )

    comparison.to_csv(
        destination / "comparison.csv",
        index=False,
    )

    # ==============================================
    # 6. VISUALIZATIONS
    # ==============================================

    for metric in [
        "MAE",
        "RMSE",
        "R2",
        "MaximumAbsoluteError",
        "P99AbsoluteError",
        "TotalTreeNodes",
    ]:

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        bars = ax.bar(
            comparison["Configuration"],
            comparison[metric],
            color="steelblue",
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3,
        )

        ax.set_title(
            f"Robust RF - {metric}"
        )

        ax.set_ylabel(metric)

        ax.tick_params(
            axis="x",
            rotation=25,
        )

        ax.margins(y=0.15)

        fig.tight_layout()

        fig.savefig(
            destination
            / f"{metric}_comparison.png",
            dpi=200,
        )

        plt.close(fig)

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETE")
    print("=" * 65)

    print("ADR 5400 retained: YES")
    print("Training targets modified: ZERO")
    print("Training bookings excluded: ZERO")
    print("Test evaluation performed: NO")

    print("Results:", destination)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    main(pilot=args.pilot)
