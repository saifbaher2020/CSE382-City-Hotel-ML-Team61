
"""Post-test diagnostic analysis of extreme Random Forest predictions.

This script does not train or modify any saved model.
The original final test evaluation remains unchanged.
"""

import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import sparse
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
    prepare_features,
    load_optimized_development,
)


# ==========================================================
# PATHS AND CONFIGURATION
# ==========================================================

REG = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

FINAL = REG / "final_test"

OUTPUT = (
    REG / "diagnostics"
    / "extreme_prediction_analysis"
)

DATA = ROOT / "data" / "H2.csv"

SPLITS = (
    ROOT / "outputs" / "splits"
    / "split_assignments.csv"
)

MODEL_PATH = (
    REG / "tuning" / "random_forest"
    / "rf_optuna_pipeline.joblib"
)

PREDICTIONS = (
    FINAL / "predictions"
    / "rf_optuna_test_predictions.csv"
)

OUTLIER_ADR = 5400.0

PROBLEM_ROW = 8999

EXTREME_ERROR = 1000.0


# ==========================================================
# INTEGRITY CHECKS
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_original_evaluation():

    selection = json.loads(
        (FINAL / "model_selection.json").read_text(
            encoding="utf-8"
        )
    )

    completed = json.loads(
        (FINAL / "evaluation_complete.json").read_text(
            encoding="utf-8"
        )
    )

    assert completed["completed"] is True

    assert selection["selected_model_id"] == "rf_optuna"

    record = next(
        item for item in selection["models"]
        if item["ModelID"] == "rf_optuna"
    )

    assert sha256_file(MODEL_PATH) == record["SHA256"]

    assert sha256_file(DATA) == selection["dataset_sha256"]

    assert sha256_file(SPLITS) == selection["split_sha256"]

    print("Original model and dataset integrity: PASSED")


# ==========================================================
# ERROR CONTRIBUTION ANALYSIS
# ==========================================================

def metrics(actual, predicted):

    return {
        "Rows": len(actual),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(
            actual, predicted
        ),
    }


def analyze_test_errors():

    p = pd.read_csv(PREDICTIONS)

    assert len(p) == 11261

    assert p["OriginalRowIndex"].is_unique

    p["Error"] = (
        p["PredictedADR"] - p["ActualADR"]
    )

    p["AbsoluteError"] = np.abs(
        p["Error"]
    )

    p["SquaredError"] = (
        p["Error"] ** 2
    )

    mask = p["AbsoluteError"] > EXTREME_ERROR

    extreme = p.loc[mask].copy()

    remaining = p.loc[~mask].copy()

    absolute_share = 100 * (
        extreme["AbsoluteError"].sum()
        / p["AbsoluteError"].sum()
    )

    squared_share = 100 * (
        extreme["SquaredError"].sum()
        / p["SquaredError"].sum()
    )

    summary = {
        "TotalTestRows": len(p),
        "ExtremeErrorRows": len(extreme),
        "ExtremeErrorRowsPct": (
            100 * len(extreme) / len(p)
        ),
        "ExtremeAbsoluteErrorContributionPct": (
            absolute_share
        ),
        "ExtremeSquaredErrorContributionPct": (
            squared_share
        ),
        "RemainingRows": len(remaining),
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT / "error_contribution.csv",
        index=False,
    )

    extreme.to_csv(
        OUTPUT / "extreme_predictions.csv",
        index=False,
    )

    full = metrics(
        p["ActualADR"],
        p["PredictedADR"],
    )

    diagnostic = metrics(
        remaining["ActualADR"],
        remaining["PredictedADR"],
    )

    comparison = pd.DataFrame([
        {
            "Configuration": "Official full test",
            **full,
        },
        {
            "Configuration": (
                "Diagnostic subset excluding extreme errors"
            ),
            **diagnostic,
        },
    ])

    comparison.to_csv(
        OUTPUT / "diagnostic_subset_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("EXTREME ERROR CONTRIBUTION")
    print("=" * 65)

    for key, value in summary.items():

        print(f"{key}: {value:.4f}")

    print("\nDiagnostic comparison:")

    print(
        comparison.round(4).to_string(index=False)
    )

    print(
        "\nIMPORTANT: Subset metrics are diagnostic only."
    )

    print(
        "They are not replacement final test results."
    )

    return p, extreme


# ==========================================================
# LOAD AND COMPARE BOOKINGS
# ==========================================================

def prepare_records(extreme):

    raw = pd.read_csv(DATA)

    splits = pd.read_csv(SPLITS)

    np.testing.assert_array_equal(
        splits["OriginalRowIndex"].to_numpy(),
        np.arange(len(raw)),
    )

    outliers = raw.index[
        raw["ADR"].eq(OUTLIER_ADR)
    ].tolist()

    assert len(outliers) == 1

    outlier_index = outliers[0]

    assert splits.loc[
        outlier_index, "Partition"
    ] == "Train"

    assert splits.loc[
        PROBLEM_ROW, "Partition"
    ] == "Test"

    assert PROBLEM_ROW in set(
        extreme["OriginalRowIndex"]
    )

    X, y, V, vy, groups = (
        load_optimized_development("regression")
    )

    assert outlier_index in X.index

    assert y.loc[outlier_index] == OUTLIER_ADR

    training_position = int(
        X.index.get_loc(outlier_index)
    )

    training_record = X.loc[
        [outlier_index]
    ].copy()

    # Agent IDs must use exactly the same handling
    # as the original optimized training loader.

    agent = pd.read_csv(
        DATA,
        usecols=["Agent"],
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    extreme_indices = (
        extreme["OriginalRowIndex"]
        .astype(int)
        .tolist()
    )

    assert splits.loc[
        extreme_indices, "Partition"
    ].eq("Test").all()

    test_raw = raw.loc[extreme_indices].copy()

    test_raw["Agent"] = agent.loc[
        extreme_indices, "Agent"
    ]

    test_features = prepare_features(
        "regression", test_raw
    )

    test_record = test_features.loc[
        [PROBLEM_ROW]
    ]

    comparison = []

    for feature in X.columns:

        a = training_record.iloc[0][feature]

        b = test_record.iloc[0][feature]

        same = (
            True if pd.isna(a) and pd.isna(b)
            else False if pd.isna(a) or pd.isna(b)
            else bool(a == b)
        )

        comparison.append({
            "Feature": feature,
            "TrainingOutlierValue": a,
            "ProblemBookingValue": b,
            "Identical": same,
        })

    comparison = pd.DataFrame(comparison)

    comparison.to_csv(
        OUTPUT / "feature_comparison.csv",
        index=False,
    )

    unique_vectors = len(
        test_features.drop_duplicates()
    )

    print("\n" + "=" * 65)
    print("BOOKING COMPARISON")
    print("=" * 65)

    print(f"Training outlier index: {outlier_index}")
    print(f"Training array position: {training_position}")
    print(f"Training outlier ADR: {OUTLIER_ADR}")
    print(f"Problem test index: {PROBLEM_ROW}")

    print(
        f"Identical selected features: "
        f"{comparison['Identical'].sum()}/"
        f"{len(comparison)}"
    )

    print(
        f"Unique feature vectors among "
        f"{len(test_features)} extreme bookings: "
        f"{unique_vectors}"
    )

    print(
        comparison.to_string(index=False)
    )

    return (
        X,
        y,
        training_position,
        training_record,
        test_record,
        test_features,
    )


# ==========================================================
# INSPECT INDIVIDUAL RANDOM FOREST TREES
# ==========================================================

def inspect_trees(
    pipeline,
    X,
    y,
    training_position,
    training_record,
    test_record,
    test_features,
    predictions,
):

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    forest = pipeline.named_steps["model"]

    assert type(forest).__name__ == (
        "RandomForestRegressor"
    )

    assert len(forest.estimators_) == 300

    assert forest.bootstrap is True

    assert hasattr(
        forest, "estimators_samples_"
    ), "Bootstrap membership is unavailable."

    # Transform only: never fit preprocessing.

    z_outlier = preprocessor.transform(
        training_record
    )

    z_problem = preprocessor.transform(
        test_record
    )

    z_extreme = preprocessor.transform(
        test_features
    )

    z_train = preprocessor.transform(X)

    if sparse.issparse(z_train):

        z_train = z_train.tocsr()

    targets = y.to_numpy()

    bootstrap_samples = (
        forest.estimators_samples_
    )

    rows = []

    for i, tree in enumerate(
        forest.estimators_
    ):

        # Prediction for the problematic booking.

        tree_prediction = float(
            tree.predict(z_problem)[0]
        )

        problem_leaf = int(
            tree.apply(z_problem)[0]
        )

        outlier_leaf = int(
            tree.apply(z_outlier)[0]
        )

        samples = np.asarray(
            bootstrap_samples[i]
        )

        outlier_copies = int(
            np.sum(samples == training_position)
        )

        same_leaf = (
            problem_leaf == outlier_leaf
        )

        # Reconstruct the actual bootstrap records
        # occupying the problematic terminal leaf.

        sample_leaves = tree.apply(
            z_train[samples]
        )

        leaf_samples = samples[
            sample_leaves == problem_leaf
        ]

        leaf_targets = targets[
            leaf_samples
        ]

        assert len(leaf_targets) > 0

        mean_target = float(
            np.mean(leaf_targets)
        )

        np.testing.assert_allclose(
            mean_target,
            tree_prediction,
            rtol=1e-5,
            atol=1e-5,
        )

        actual_outlier_copies = int(
            np.sum(
                leaf_samples == training_position
            )
        )

        influenced = (
            actual_outlier_copies > 0
        )

        if influenced:

            assert same_leaf

            assert (
                actual_outlier_copies
                == outlier_copies
            )

        contribution = (
            actual_outlier_copies * OUTLIER_ADR
            / len(leaf_targets)
        )

        all_predictions = tree.predict(
            z_extreme
        )

        rows.append({
            "Tree": i + 1,
            "TreePrediction": tree_prediction,
            "ProblemLeaf": problem_leaf,
            "OutlierLeaf": outlier_leaf,
            "SameLeaf": same_leaf,
            "OutlierBootstrapCopies": outlier_copies,
            "OutlierCopiesInProblemLeaf": (
                actual_outlier_copies
            ),
            "OutlierInfluencedLeaf": influenced,
            "LeafBootstrapRows": len(leaf_targets),
            "LeafUniqueTrainingRows": (
                len(np.unique(leaf_samples))
            ),
            "LeafMeanADR": mean_target,
            "LeafMaximumADR": float(
                leaf_targets.max()
            ),
            "OutlierContributionToLeafMean": (
                contribution
            ),
            "MinimumExtremeBookingPrediction": (
                float(np.min(all_predictions))
            ),
            "MaximumExtremeBookingPrediction": (
                float(np.max(all_predictions))
            ),
        })

    trees = pd.DataFrame(rows)

    trees.to_csv(
        OUTPUT / "tree_diagnostics.csv",
        index=False,
    )

    reconstructed = trees[
        "TreePrediction"
    ].mean()

    pipeline_prediction = float(
        pipeline.predict(test_record)[0]
    )

    saved_prediction = float(
        predictions.loc[
            predictions["OriginalRowIndex"].eq(
                PROBLEM_ROW
            ),
            "PredictedADR",
        ].iloc[0]
    )

    np.testing.assert_allclose(
        reconstructed,
        pipeline_prediction,
        rtol=1e-8,
    )

    np.testing.assert_allclose(
        pipeline_prediction,
        saved_prediction,
        rtol=1e-5,
    )

    influenced = trees[
        trees["OutlierInfluencedLeaf"]
    ]

    unaffected = trees[
        ~trees["OutlierInfluencedLeaf"]
    ]

    direct_contribution = (
        trees["OutlierContributionToLeafMean"].sum()
        / len(trees)
    )

    summary = {
        "TotalTrees": len(trees),
        "TreesPredictingAbove1000": int(
            trees["TreePrediction"].gt(1000).sum()
        ),
        "TreesContainingOutlierInBootstrap": int(
            trees["OutlierBootstrapCopies"].gt(0).sum()
        ),
        "TreesSharingLeafWithOutlier": int(
            trees["SameLeaf"].sum()
        ),
        "TreesWithActualOutlierInProblemLeaf": (
            len(influenced)
        ),
        "TreesWithoutOutlierInProblemLeaf": (
            len(unaffected)
        ),
        "MeanInfluencedTreePrediction": (
            influenced["TreePrediction"].mean()
        ),
        "MeanUnaffectedTreePrediction": (
            unaffected["TreePrediction"].mean()
        ),
        "MinimumTreePrediction": (
            trees["TreePrediction"].min()
        ),
        "MedianTreePrediction": (
            trees["TreePrediction"].median()
        ),
        "MaximumTreePrediction": (
            trees["TreePrediction"].max()
        ),
        "DirectOutlierContributionToForestMean": (
            direct_contribution
        ),
        "ReconstructedForestPrediction": (
            reconstructed
        ),
        "OriginalSavedPrediction": (
            saved_prediction
        ),
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT / "tree_summary.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("RANDOM FOREST TREE DIAGNOSTICS")
    print("=" * 65)

    for key, value in summary.items():

        print(f"{key}: {value:.4f}")

    print(
        "\nReconstructed forest prediction: PASSED"
    )

    print(
        "Original prediction verification: PASSED"
    )

    print("\nHighest tree predictions:")

    print(
        trees.nlargest(15, "TreePrediction")[
            [
                "Tree",
                "TreePrediction",
                "OutlierCopiesInProblemLeaf",
                "LeafBootstrapRows",
                "LeafMaximumADR",
            ]
        ].round(4).to_string(index=False)
    )

    return trees


# ==========================================================
# DIAGNOSTIC FIGURES
# ==========================================================

def generate_figures(p, extreme, trees):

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

    # 1. Error contribution

    extreme_share = (
        extreme["SquaredError"].sum()
        / p["SquaredError"].sum()
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.pie(
        [extreme_share, 1 - extreme_share],
        labels=["Extreme errors", "Other errors"],
        autopct="%.2f%%",
        colors=["#DC2626", "#3979C5"],
        startangle=90,
    )

    ax.set_title(
        "Contribution to Total Squared Error"
    )

    save(fig, "squared_error_contribution.png")

    # 2. Individual tree predictions

    ordered = trees.sort_values(
        "TreePrediction"
    ).reset_index(drop=True)

    colors = np.where(
        ordered["OutlierInfluencedLeaf"],
        "#DC2626",
        "#3979C5",
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        np.arange(1, len(ordered) + 1),
        ordered["TreePrediction"],
        color=colors,
        width=1.0,
    )

    ax.axhline(
        75,
        linestyle="--",
        color="#16865B",
        label="Actual ADR",
    )

    ax.axhline(
        trees["TreePrediction"].mean(),
        linestyle="--",
        color="#D97706",
        label="Forest prediction",
    )

    ax.set_xlabel("Trees sorted by prediction")
    ax.set_ylabel("Predicted ADR")

    ax.set_title(
        "Individual Random Forest Tree Predictions"
    )

    ax.legend()

    save(fig, "individual_tree_predictions.png")

    # 3. Distribution of predictions

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(
        trees["TreePrediction"],
        bins=40,
        color="#3979C5",
        edgecolor="white",
    )

    ax.set_xlabel("Individual tree prediction")
    ax.set_ylabel("Number of trees")

    ax.set_title(
        "Distribution of Tree Predictions"
    )

    save(fig, "tree_prediction_distribution.png")

    # 4. Trees with and without the outlier

    groups = [
        trees.loc[
            ~trees["OutlierInfluencedLeaf"],
            "TreePrediction",
        ],
        trees.loc[
            trees["OutlierInfluencedLeaf"],
            "TreePrediction",
        ],
    ]

    valid = [
        (label, values)
        for label, values in zip(
            ["Without outlier in leaf",
             "With outlier in leaf"],
            groups,
        )
        if len(values) > 0
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.boxplot(
        [values for _, values in valid]
    )

    ax.set_xticks(
        range(1, len(valid) + 1),
        [label for label, _ in valid],
    )

    ax.set_ylabel("Tree prediction")

    ax.set_title(
        "Tree Predictions by Outlier Membership"
    )

    save(fig, "outlier_influence_comparison.png")

    print("\nGenerated 4 diagnostic graphs.")


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 65)
    print("REGRESSION EXTREME PREDICTION DIAGNOSTICS")
    print("=" * 65)

    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    verify_original_evaluation()

    p, extreme = analyze_test_errors()

    (
        X,
        y,
        training_position,
        training_record,
        test_record,
        test_features,
    ) = prepare_records(extreme)

    pipeline = joblib.load(MODEL_PATH)

    trees = inspect_trees(
        pipeline,
        X,
        y,
        training_position,
        training_record,
        test_record,
        test_features,
        p,
    )

    generate_figures(
        p, extreme, trees
    )

    verify_original_evaluation()

    print(f"\nOutputs: {OUTPUT}")

    print("\nNo models retrained.")
    print("No data removed.")
    print("No hyperparameters changed.")
    print("Original final test results preserved.")
    print("POST-TEST DIAGNOSTICS COMPLETE.")


if __name__ == "__main__":

    with threadpool_limits(limits=4):

        main()
