import json
import hashlib
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[3]

BASE = ROOT / "outputs/milestone2/regression"

OUT = BASE / "final_comparison"

FIGURES = OUT / "figures"

ROBUST = BASE / "robustness"

OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(exist_ok=True)

sources = {}

ALGORITHMS = [
    "Linear Regression",
    "Random Forest",
    "XGBoost",
]


# ==================================================
# 1. HELPERS
# ==================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_csv(relative_path):

    path = BASE / relative_path

    assert path.is_file(), path

    sources[str(path.relative_to(ROOT))] = sha256(path)

    return pd.read_csv(path)


def read_json(relative_path):

    path = BASE / relative_path

    assert path.is_file(), path

    sources[str(path.relative_to(ROOT))] = sha256(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def select_one(table, **conditions):

    mask = np.ones(len(table), dtype=bool)

    for column, value in conditions.items():
        mask &= table[column].eq(value).to_numpy()

    selected = table.loc[mask]

    assert len(selected) == 1, conditions

    return selected.iloc[0]


def save(table, name):

    table.to_csv(
        OUT / name,
        index=False,
    )


def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    assert len(actual) == len(predicted)
    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()
    assert (actual >= 0).all()

    error = predicted - actual

    absolute = np.abs(error)

    positive = actual > 0

    return {
        "Rows": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "Bias": error.mean(),
        "MedianAbsoluteError": np.median(absolute),
        "P95AbsoluteError": np.percentile(absolute, 95),
        "P99AbsoluteError": np.percentile(absolute, 99),
        "MaximumAbsoluteError": absolute.max(),
        "ErrorsAbove100": int((absolute > 100).sum()),
        "ErrorsAbove500": int((absolute > 500).sum()),
        "NegativePredictions": int((predicted < 0).sum()),

        # Nafs definition le kol el models
        # Percentage error lel ADR el positive bas

        "PositiveADRRows": int(positive.sum()),

        "Within10Pct_PositiveADR": 100 * np.mean(
            absolute[positive] <= 0.1 * actual[positive]
        ),

        "Within10ADR": 100 * np.mean(absolute <= 10),
    }


def plot_comparison(table, label, columns, title, filename):

    ax = table.set_index(label)[columns].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    ax.set_title(title)

    ax.grid(axis="y", alpha=0.2)

    ax.set_axisbelow(True)

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8,
        )

    ax.margins(y=0.2)

    ax.figure.tight_layout()

    ax.figure.savefig(
        FIGURES / filename,
        dpi=200,
    )

    plt.close(ax.figure)


print("=" * 65)
print("FINAL REGRESSION COMPARISON")
print("=" * 65)

print("Training: DISABLED")
print("New test inference: DISABLED")


# ==================================================
# 2. VALIDATION RESULTS
# ==================================================

historical = read_csv(
    "comparison/all_models_metrics.csv"
)

linear = read_csv(
    "final_linear_verification/final_metrics.csv"
)

rf = read_csv(
    "robustness/aggregation/comparison.csv"
)

xgb = read_csv(
    "robustness/xgb_efficiency_benchmark/"
    "accuracy_verification.csv"
)

linear_final = select_one(
    linear,
    Dataset="Validation",
    Constraint="Nonnegative",
)

rf_final = select_one(
    rf,
    Method="Median",
)

xgb_final = select_one(
    xgb,
    Device="cpu",
)

final_rows = {
    "Linear Regression": linear_final,
    "Random Forest": rf_final,
    "XGBoost": xgb_final,
}

validation = pd.DataFrame([
    {
        "Algorithm": name,
        "MAE": row["MAE"],
        "RMSE": row["RMSE"],
        "R2": row["R2"],
        "Rows": 11284,
    }
    for name, row in final_rows.items()
])

save(validation, "validation_results.csv")


# ==================================================
# 3. BASELINE VS TUNED VS FINAL
# ==================================================

configurations = {
    "Linear Regression": (
        "M2_linear_regression",
        "M2_linear_regression",
    ),
    "Random Forest": (
        "M2_rf_raw",
        "M2_rf_optuna",
    ),
    "XGBoost": (
        "M2_xgb_raw",
        "M2_xgb_optuna",
    ),
}

rows = []

for algorithm, ids in configurations.items():

    baseline = select_one(
        historical,
        ID=ids[0],
    )

    tuned = select_one(
        historical,
        ID=ids[1],
    )

    final = final_rows[algorithm]

    row = {
        "Algorithm": algorithm,
        "BaselineID": ids[0],
        "TunedID": ids[1],

        "BaselineDescription": {
            "Linear Regression":
                "Existing M2 log-target baseline",
            "Random Forest":
                "Untuned raw-target Random Forest",
            "XGBoost":
                "Untuned raw-target XGBoost",
        }[algorithm],

        "TunedDescription": {
            "Linear Regression":
                "Grid winner verified equivalent to M2 baseline",
            "Random Forest":
                "Optuna selected configuration",
            "XGBoost":
                "Optuna selected configuration",
        }[algorithm],

        "FinalDescription": {
            "Linear Regression":
                "Grid winner with nonnegative clipping",
            "Random Forest":
                "Tuned RF with median tree aggregation",
            "XGBoost":
                "Pseudo-Huber slope 20 with nonnegative clipping",
        }[algorithm],

        "FeaturePolicy": "M2 optimized 17 features",
        "Evaluation": "Validation",
    }

    for metric in ["MAE", "RMSE", "R2"]:

        row[f"Baseline_{metric}"] = baseline[metric]
        row[f"Tuned_{metric}"] = tuned[metric]
        row[f"Final_{metric}"] = final[metric]

    row["BaselineToFinalMAEReductionPct"] = (
        100 * (
            baseline["MAE"] - final["MAE"]
        ) / baseline["MAE"]
    )

    row["BaselineToTunedMAEReductionPct"] = (
        100 * (baseline["MAE"] - tuned["MAE"])
        / baseline["MAE"]
    )

    row["TunedToFinalMAEReductionPct"] = (
        100 * (tuned["MAE"] - final["MAE"])
        / tuned["MAE"]
    )

    rows.append(row)

baseline_comparison = pd.DataFrame(rows)

save(
    baseline_comparison,
    "baseline_vs_tuned.csv",
)

# Kol el official historical configurations
# Ridge wel Huber standalone mesh included

official_history = historical[
    historical["Algorithm"].isin(
        ALGORITHMS + ["Dummy"]
    )
].copy()

save(
    official_history,
    "historical_validation_results.csv",
)


# ==================================================
# 4. GROUPED CROSS-VALIDATION
# ==================================================

linear_grid = read_csv(
    "tuning/linear_regression/grid_results.csv"
)

linear_config = read_json(
    "tuning/linear_regression/best_config.json"
)

best_linear = linear_grid.sort_values(
    ["CV_MAE", "Configuration"]
).iloc[0]

assert np.isclose(
    best_linear["CV_MAE"],
    linear_config["cv_mae"],
)

rf_cv = read_csv(
    "robustness/aggregation_cross_validation/"
    "cv_summary.csv"
)

xgb_cv = read_csv(
    "robustness/xgb_cross_validation/cv_summary.csv"
)

best_rf_cv = select_one(
    rf_cv,
    Method="Median",
)

best_xgb_cv = select_one(
    xgb_cv,
    HuberSlope=20,
    Method="NonNegative",
)

cv = pd.DataFrame([
    {
        "Algorithm": "Linear Regression",
        "MeanMAE": best_linear["CV_MAE"],
        "StdMAE": best_linear["CV_MAE_STD"],
        "MeanRMSE": best_linear["CV_RMSE"],
        "MeanR2": best_linear["CV_R2"],
        "Folds": 5,
    },
    {
        "Algorithm": "Random Forest",
        "MeanMAE": best_rf_cv["MeanMAE"],
        "StdMAE": best_rf_cv["StdMAE"],
        "MeanRMSE": best_rf_cv["MeanRMSE"],
        "MeanR2": best_rf_cv["MeanR2"],
        "Folds": 5,
    },
    {
        "Algorithm": "XGBoost",
        "MeanMAE": best_xgb_cv["MeanMAE"],
        "StdMAE": best_xgb_cv["StdMAE"],
        "MeanRMSE": best_xgb_cv["MeanRMSE"],
        "MeanR2": best_xgb_cv["MeanR2"],
        "Folds": 5,
    },
])

save(cv, "cross_validation.csv")

save(linear_grid, "linear_grid_search.csv")

# Nefsel ta2seer el feature optimization
# 3an el grid search wel clipping

raw_reference = select_one(
    linear_grid,
    Configuration=1,
)

assert raw_reference["fit_intercept"]
assert not raw_reference["log_target"]

assert best_linear["log_target"]

linear_cv_comparison = pd.DataFrame([
    {
        "Configuration": "Raw-target reference",
        "GridConfiguration":
            raw_reference["Configuration"],
        "Features": 17,
        "Folds": 5,
        "MeanMAE": raw_reference["CV_MAE"],
        "MeanRMSE": raw_reference["CV_RMSE"],
        "MeanR2": raw_reference["CV_R2"],
    },
    {
        "Configuration": "Selected grid winner",
        "GridConfiguration":
            best_linear["Configuration"],
        "Features": 17,
        "Folds": 5,
        "MeanMAE": best_linear["CV_MAE"],
        "MeanRMSE": best_linear["CV_RMSE"],
        "MeanR2": best_linear["CV_R2"],
    },
])

linear_cv_comparison["MAEReductionPct"] = (
    100 * (
        raw_reference["CV_MAE"]
        - linear_cv_comparison["MeanMAE"]
    ) / raw_reference["CV_MAE"]
)

save(
    linear_cv_comparison,
    "linear_same_feature_cv_comparison.csv",
)

linear_stages = []

for label, model_id in [
    ("M1 original feature policy and raw target",
     "M1_linear_regression"),
    ("M2 optimized features and log target",
     "M2_linear_regression"),
]:

    record = select_one(historical, ID=model_id)

    linear_stages.append({
        "Stage": label,
        "Features": int(record["Features"]),
        "MAE": record["MAE"],
        "RMSE": record["RMSE"],
        "R2": record["R2"],
    })

linear_stages.append({
    "Stage": "M2 grid winner - verified equivalent",
    "Features": 17,
    "MAE": linear_stages[-1]["MAE"],
    "RMSE": linear_stages[-1]["RMSE"],
    "R2": linear_stages[-1]["R2"],
})

linear_stages.append({
    "Stage": "M2 grid winner with nonnegative clipping",
    "Features": 17,
    "MAE": linear_final["MAE"],
    "RMSE": linear_final["RMSE"],
    "R2": linear_final["R2"],
})

save(
    pd.DataFrame(linear_stages),
    "linear_development_stages.csv",
)


# ==================================================
# 5. FINAL HYPERPARAMETERS
# ==================================================

rf_config = read_json(
    "tuning/random_forest/best_config.json"
)

xgb_config = read_json(
    "robustness/robust_xgb_training/"
    "XGB_Huber_20/config.json"
)

rf_search = read_json(
    "tuning/random_forest/manifest.json"
)

xgb_search = read_json(
    "tuning/xgboost/manifest.json"
)

original_xgb_config = read_json(
    "tuning/xgboost/best_config.json"
)

hyperparameters = {
    "Linear Regression": {
        "method": "Grid search",
        "configurations": 12,
        "folds": 5,
        "parameters": linear_config["params"],
        "search_space": linear_config["search_space"],
        "nonnegative_predictions": True,
    },

    "Random Forest": {
        "method": "Optuna followed by aggregation CV",
        "optuna_trials": 20,
        "parameters": rf_config["params"],
        "search_space": rf_search["space"],
        "criterion": "squared_error",
        "aggregation": "median",
        "random_state": 42,
        "n_jobs": 8,
    },

    "XGBoost": {
        "method": "Optuna followed by robust loss CV",
        "optuna_trials": 100,
        "original_tuned_parameters":
            original_xgb_config["params"],
        "original_search_space": xgb_search["space"],
        "final_parameters": xgb_config["parameters"],
        "robustness_slopes_tested": [10, 20, 50],
        "recommended_inference_device": "cpu",
        "nonnegative_predictions": True,
    },
}

(OUT / "hyperparameters.json").write_text(
    json.dumps(hyperparameters, indent=4),
    encoding="utf-8",
)


# ==================================================
# 6. ORIGINAL TEST EVIDENCE
# ==================================================

original_test = read_csv(
    "final_test/test_metrics.csv"
)

original_ids = [
    "m1_dummy",
    "m2_dummy",
    "m1_linear",
    "m2_linear",
    "rf_raw",
    "rf_log",
    "rf_optuna",
    "xgb_raw",
    "xgb_log",
    "xgb_optuna",
]

original_test = original_test[
    original_test["ModelID"].isin(original_ids)
].copy()

assert len(original_test) == 10

save(
    original_test,
    "original_test_results.csv",
)

original_completion = read_json(
    "final_test/evaluation_complete.json"
)

assert original_completion["completed"]

revised_completion = read_json(
    "revised_test/evaluation_complete.json"
)

assert revised_completion["status"] == "COMPLETE"
assert revised_completion["independent_test"] is False


# ==================================================
# 7. REVISED TEST COMPARISON
# ==================================================

test = read_csv(
    "revised_test/all_test_predictions.csv"
)

linear_test = read_csv(
    "final_linear_verification/"
    "historical_test_comparison.csv"
)

assert len(test) == 11261
assert len(linear_test) == 11261

assert test["OriginalRowIndex"].is_unique
assert linear_test["OriginalRowIndex"].is_unique

linear_test = linear_test.set_index(
    "OriginalRowIndex"
).loc[test["OriginalRowIndex"]]

actual = test["ActualADR"].to_numpy()

np.testing.assert_allclose(
    actual,
    linear_test["ActualADR"].to_numpy(),
    atol=1e-8,
    rtol=0,
)

# Benesta5dem el saved predictions
# Mesh ben3eed inference 3ala el test

original_predictions = {
    "Linear Regression":
        linear_test["OriginalPrediction"].to_numpy(),

    "Random Forest":
        test["Original_RF"].to_numpy(),

    "XGBoost":
        test["Original_XGB"].to_numpy(),
}

final_predictions = {
    "Linear Regression":
        linear_test["NonnegativePrediction"].to_numpy(),

    "Random Forest":
        test["Median_RF"].to_numpy(),

    "XGBoost":
        test["XGB_Huber_20"].to_numpy(),
}

test_rows = []

for name in ALGORITHMS:

    test_rows.append({
        "Algorithm": name,
        "Evaluation": "Original independent test",
        **metrics(actual, original_predictions[name]),
    })

    test_rows.append({
        "Algorithm": name,
        "Evaluation": (
            "Historical predictions postprocessed"
            if name == "Linear Regression"
            else "Post-test robustness assessment"
        ),
        **metrics(actual, final_predictions[name]),
    })

test_comparison = pd.DataFrame(test_rows)

save(
    test_comparison,
    "revised_test_results.csv",
)

final_test = test_comparison[
    test_comparison["Evaluation"].ne(
        "Original independent test"
    )
].copy()

save(
    final_test,
    "final_model_test_summary.csv",
)

# Net2aked men el values ma3 el historical results

for name, model_id in [
    ("Linear Regression", "m2_linear"),
    ("Random Forest", "rf_optuna"),
    ("XGBoost", "xgb_optuna"),
]:

    expected = select_one(
        original_test,
        ModelID=model_id,
    )

    measured = metrics(
        actual,
        original_predictions[name],
    )

    for metric in ["MAE", "RMSE", "R2"]:

        np.testing.assert_allclose(
            measured[metric],
            expected[metric],
            rtol=1e-6,
            atol=1e-6,
        )

print("Historical test evidence: VERIFIED")

predictions = pd.DataFrame({
    "OriginalRowIndex": test["OriginalRowIndex"],
    "ActualADR": actual,
})

for name in ALGORITHMS:

    predictions[name + " Original"] = (
        original_predictions[name]
    )

    predictions[name + " Final"] = (
        final_predictions[name]
    )

save(
    predictions,
    "aligned_test_predictions.csv",
)


# ==================================================
# 8. OUTLIER ROBUSTNESS
# ==================================================

techniques = {
    "Linear Regression":
        "Nonnegative clipping; log target retained",
    "Random Forest": "Median tree aggregation",
    "XGBoost":
        "Pseudo-Huber loss, slope 20, and nonnegative clipping",
}

robustness_rows = []

for name in ALGORITHMS:

    before = metrics(
        actual,
        original_predictions[name],
    )

    after = metrics(
        actual,
        final_predictions[name],
    )

    robustness_rows.append({
        "Algorithm": name,
        "Technique": techniques[name],

        "OriginalEvaluation":
            "Original independent test",

        "FinalEvaluation": (
            "Historical predictions postprocessed"
            if name == "Linear Regression"
            else "Post-test robustness assessment"
        ),

        "OriginalTestMAE": before["MAE"],
        "FinalTestMAE": after["MAE"],

        "OriginalTestRMSE": before["RMSE"],
        "FinalTestRMSE": after["RMSE"],

        "OriginalErrorsAbove500": before["ErrorsAbove500"],
        "FinalErrorsAbove500": after["ErrorsAbove500"],

        "OriginalNegativePredictions":
            before["NegativePredictions"],

        "FinalNegativePredictions":
            after["NegativePredictions"],

        "MAEReductionPct": 100 * (
            before["MAE"] - after["MAE"]
        ) / before["MAE"],
    })

robustness = pd.DataFrame(robustness_rows)

save(
    robustness,
    "robustness_comparison.csv",
)

linear_influence = read_csv(
    "tuning/linear_regression/outlier_influence.csv"
)

save(
    linear_influence,
    "linear_outlier_influence.csv",
)

# El 65 bookings elly kano affected
# Bel original Random Forest problem

affected = read_csv(
    "revised_test/original_65_affected_bookings.csv"
)

assert len(affected) == 65

affected_predictions = predictions[
    predictions["OriginalRowIndex"].isin(
        affected["OriginalRowIndex"]
    )
].copy()

assert len(affected_predictions) == 65

save(
    affected_predictions,
    "affected_65_bookings.csv",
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
    ("300+", 300, np.inf),
]

band_rows = []

for name, pred in final_predictions.items():

    for label, low, high in bands:

        mask = (actual >= low) & (actual < high)

        if not mask.any():
            continue

        band_rows.append({
            "Algorithm": name,
            "ADRRange": label,
            "Rows": int(mask.sum()),
            "MAE": mean_absolute_error(
                actual[mask],
                pred[mask],
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    actual[mask],
                    pred[mask],
                )
            ),
        })

band_results = pd.DataFrame(band_rows)

save(
    band_results,
    "performance_by_adr_range.csv",
)


# ==================================================
# 10. EFFICIENCY RESULTS
# ==================================================

rf_resources = read_csv(
    "robustness/rf_efficiency_benchmark/"
    "model_resources.csv"
)

xgb_resources = read_csv(
    "robustness/xgb_efficiency_benchmark/"
    "model_resources.csv"
)

benchmark = read_csv(
    "robustness/xgb_efficiency_benchmark/"
    "rf_xgb_comparison.csv"
)

rf_resource = select_one(
    rf_resources,
    Model="Leaf_1",
)

xgb_resource = select_one(
    xgb_resources,
    Model="XGB_Huber_20",
)

linear_resources = read_csv(
    "robustness/linear_efficiency_benchmark/"
    "model_resources.csv"
)

linear_resource = select_one(
    linear_resources,
    Model="Linear Regression",
)

efficiency = pd.DataFrame([
    {
        "Algorithm": "Linear Regression",
        "ModelSizeMiB":
            linear_resource["ModelFileSizeMiB"],
        "LoadingSeconds":
            linear_resource["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            linear_resource["LoadingRAMIncreaseMiB"],
    },
    {
        "Algorithm": "Random Forest",
        "ModelSizeMiB":
            rf_resource["ModelFileSizeMB"],
        "LoadingSeconds":
            rf_resource["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            rf_resource["EstimatedLoadingRAMIncreaseMB"],
    },
    {
        "Algorithm": "XGBoost",
        "ModelSizeMiB":
            xgb_resource["ModelFileSizeMiB"],
        "LoadingSeconds":
            xgb_resource["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            xgb_resource["EstimatedLoadingRAMIncreaseMiB"],
    },
])

save(
    efficiency,
    "efficiency_comparison.csv",
)

save(
    benchmark,
    "existing_inference_benchmark.csv",
)


# ==================================================
# 11. SCOPE
# ==================================================

# Regression dimensionality reduction is handled
# separately by the responsible team member.


# ==================================================
# 12. FINAL VISUALIZATIONS
# ==================================================

for metric in ["MAE", "RMSE", "R2"]:

    plot_comparison(
        baseline_comparison,
        "Algorithm",
        [
            f"Baseline_{metric}",
            f"Tuned_{metric}",
            f"Final_{metric}",
        ],
        f"Validation {metric}: Development Stages",
        f"baseline_vs_final_{metric}.png",
    )

    graph = test_comparison.copy()

    graph["Stage"] = np.where(
        graph["Evaluation"].eq(
            "Original independent test"
        ),
        "Original independent",
        "Post-test assessment",
    )

    pivot = graph.pivot(
        index="Algorithm",
        columns="Stage",
        values=metric,
    ).reindex(ALGORITHMS)

    plot_comparison(
        pivot.reset_index(),
        "Algorithm",
        ["Original independent", "Post-test assessment"],
        f"{metric}: Independent Test vs Post-test Assessment",
        f"test_original_vs_revised_{metric}.png",
    )

plot_comparison(
    linear_cv_comparison,
    "Configuration",
    ["MeanMAE"],
    "Linear Regression: Same-feature Grouped CV",
    "linear_same_feature_cv_mae.png",
)

plot_comparison(
    cv,
    "Algorithm",
    ["MeanMAE"],
    "Grouped Cross-Validation MAE",
    "cross_validation_mae.png",
)

plot_comparison(
    robustness,
    "Algorithm",
    [
        "OriginalErrorsAbove500",
        "FinalErrorsAbove500",
    ],
    "Extreme Errors: Original vs Post-test Assessment",
    "extreme_error_comparison.png",
)

band_pivot = band_results.pivot(
    index="ADRRange",
    columns="Algorithm",
    values="MAE",
).reindex([label for label, _, _ in bands])

plot_comparison(
    band_pivot.reset_index(),
    "ADRRange",
    ALGORITHMS,
    "Revised Assessment MAE by ADR Range",
    "adr_range_comparison.png",
)




# ==================================================
# 13. FINAL MODEL SELECTION
# ==================================================

assert cv.loc[
    cv["MeanMAE"].idxmin(),
    "Algorithm"
] == "Random Forest"

selection = {
    "OfficialAlgorithms": ALGORITHMS,

    "PrimaryModel": "Median Random Forest",

    "SelectionMetric": "Grouped CV MAE",

    "PrimaryCVMAE": float(
        best_rf_cv["MeanMAE"]
    ),

    "EfficiencyAlternative": "XGBoost Pseudo-Huber 20",

    "LinearReference": "Log Linear Regression",

    "TrainingRows": 56354,
    "ValidationRows": 11284,
    "EligibleTestRows": 11261,

    "ADR5400Retained": True,
    "TargetCapping": False,
    "AdditionalTrainingPerformed": False,
    "NewTestInferencePerformed": False,

    "EfficiencyBenchmarkComplete": True,

    "ImportantNotes": [
        "Original independent test evidence preserved.",
        "Revised RF and XGBoost assessments are not independent.",
        "Linear nonnegative test results reuse historical predictions.",
        "CV metrics are development estimates after model selection.",
        "Dimensionality reduction is outside this regression workflow.",
        "All three efficiency benchmarks completed in separate runs.",
        "Linear grid winner matches the existing M2 baseline.",
        "Same-feature Linear CV comparison is reported separately.",
        "M1 to M2 improvement combines feature and target changes.",
        "Revised test assessments are not fresh independent evaluations.",
        "Loading RAM increase is not peak inference memory.",
    ],
}

(OUT / "model_selection.json").write_text(
    json.dumps(selection, indent=4),
    encoding="utf-8",
)


# ==================================================
# 14. SOURCE INTEGRITY
# ==================================================

for path, expected_hash in sources.items():

    assert sha256(
        ROOT / path
    ) == expected_hash, path

(OUT / "source_manifest.json").write_text(
    json.dumps(sources, indent=4),
    encoding="utf-8",
)


# ==================================================
# 15. TERMINAL SUMMARY
# ==================================================

print("\nVALIDATION RESULTS")

print(
    validation[
        ["Algorithm", "MAE", "RMSE", "R2"]
    ].round(4).to_string(index=False)
)

print("\nCROSS-VALIDATION")

print(
    cv[
        ["Algorithm", "MeanMAE", "MeanRMSE", "MeanR2"]
    ].round(4).to_string(index=False)
)

print("\nREVISED TEST ASSESSMENT")

print(
    final_test[
        ["Algorithm", "MAE", "RMSE", "R2"]
    ].round(4).to_string(index=False)
)

print("\nPrimary model: Median Random Forest")
print("Efficiency alternative: XGBoost")
print("Source artifacts unchanged: YES")
print("New training: NO")
print("New test inference: NO")
print("Official regression algorithms: 3")
print("Results:", OUT)
print("FINAL COMPARISON COMPLETE")
