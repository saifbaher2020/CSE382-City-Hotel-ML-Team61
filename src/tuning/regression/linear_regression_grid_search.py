import sys
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone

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
    make_cv,
)


# ==================================================
# CONFIGURATION
# ==================================================

OUT = (
    ROOT / "outputs" / "milestone2"
    / "regression" / "tuning" / "linear_regression"
)

REFERENCE = (
    ROOT / "outputs" / "baselines_optimized" / "regression"
    / "linear_regression_pipeline.joblib"
)

GRID = {
    "log_target": [False, True],
    "fit_intercept": [True, False],
    "tol": [1e-6, 1e-8, 1e-10],
}


def build_pipeline(params):

    return make_optimized_pipeline(
        "regression",
        LinearRegression(
            fit_intercept=params["fit_intercept"],
            tol=params["tol"],
        ),
        log_target=params["log_target"],
    )


def metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    assert np.isfinite(predicted).all()

    error = np.abs(actual - predicted)

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "R2": float(
            r2_score(actual, predicted)
        ),
        "P99AbsoluteError": float(
            np.percentile(error, 99)
        ),
        "MaximumAbsoluteError": float(error.max()),
        "NegativePredictions": int(
            (predicted < 0).sum()
        ),
    }


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)

    print("LINEAR REGRESSION OPTIMIZATION")
    print("=" * 60)

    # Nafs el data wel splits elly estakhdemnah abl keda

    X, y, V, vy, groups = load_optimized_development(
        "regression"
    )

    groups = np.asarray(groups)

    assert X.shape == (56354, 17)
    assert V.shape == (11284, 17)
    assert X.index.equals(y.index)
    assert V.index.equals(vy.index)
    assert y.eq(5400).sum() == 1
    assert (y >= 0).all()

    print("Training rows:", len(X))
    print("Validation rows:", len(V))
    print("ADR 5400 retained: YES")

    # Net2aked en mafish duplicate group leakage

    folds = list(
        make_cv(
            "regression", n_splits=5
        ).split(X, y, groups)
    )

    assert len(folds) == 5

    coverage = np.zeros(len(X), dtype=int)

    for a, b in folds:

        assert not set(groups[a]).intersection(
            groups[b]
        )

        coverage[b] += 1

    assert np.all(coverage == 1)

    print("Grouped CV: VERIFIED")

    # ==================================================
    # GRID SEARCH
    # ==================================================

    results = []
    fold_results = []

    configurations = list(ParameterGrid(GRID))

    for number, params in enumerate(
        configurations, start=1
    ):

        current = []

        for fold, (a, b) in enumerate(
            folds, start=1
        ):

            pipeline = build_pipeline(params)

            start = perf_counter()

            pipeline.fit(
                X.iloc[a],
                y.iloc[a],
            )

            elapsed = perf_counter() - start

            raw = pipeline.predict(X.iloc[b])

            assert np.isfinite(raw).all()

            predicted = np.maximum(raw, 0)

            row = {
                "Configuration": number,
                "Fold": fold,
                **params,
                **metrics(y.iloc[b], predicted),
                "TrainingSeconds": elapsed,
            }

            current.append(row)
            fold_results.append(row)

        table = pd.DataFrame(current)

        summary = {
            "Configuration": number,
            **params,
            "CV_MAE": table["MAE"].mean(),
            "CV_MAE_STD": table["MAE"].std(),
            "CV_RMSE": table["RMSE"].mean(),
            "CV_R2": table["R2"].mean(),
            "TrainingSeconds": table[
                "TrainingSeconds"
            ].sum(),
        }

        results.append(summary)

        print(
            f"Config {number:02}/{len(configurations)}"
            f" | Log={params['log_target']}"
            f" | Intercept={params['fit_intercept']}"
            f" | Tol={params['tol']:.0e}"
            f" | CV MAE={summary['CV_MAE']:.4f}",
            flush=True,
        )

        pd.DataFrame(results).to_csv(
            OUT / "grid_results.csv",
            index=False,
        )

        pd.DataFrame(fold_results).to_csv(
            OUT / "fold_results.csv",
            index=False,
        )

    summary = pd.DataFrame(results).sort_values(
        ["CV_MAE", "Configuration"]
    )

    summary.to_csv(
        OUT / "grid_results.csv",
        index=False,
    )

    best = summary.iloc[0]

    best_params = {
        "log_target": bool(best["log_target"]),
        "fit_intercept": bool(best["fit_intercept"]),
        "tol": float(best["tol"]),
    }

    config = {
        "model": "LinearRegression",
        "params": best_params,
        "search_space": GRID,
        "cv_folds": 5,
        "selection_metric": "MAE",
        "cv_mae": float(best["CV_MAE"]),
        "nonnegative_predictions": True,
        "training_rows": len(X),
        "test_evaluated": False,
    }

    (OUT / "best_config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    print("\nBEST PARAMETERS:", best_params)

    print(f"Best CV MAE: {best['CV_MAE']:.4f}")

    # ==================================================
    # FINAL TRAINING
    # ==================================================

    final = build_pipeline(best_params)

    start = perf_counter()

    final.fit(X, y)

    training_time = perf_counter() - start

    path = OUT / "linear_optuna_free_pipeline.joblib"

    joblib.dump(final, path, compress=3)

    final = joblib.load(path)

    reference = joblib.load(REFERENCE)

    # ==================================================
    # VALIDATION COMPARISON
    # ==================================================

    rows = []

    predictions = {
        "OriginalRowIndex": V.index,
        "ActualADR": vy.to_numpy(),
    }

    for name, model in [
        ("Existing_Linear", reference),
        ("Tuned_Linear", final),
    ]:

        raw = model.predict(V)

        assert np.isfinite(raw).all()

        predictions[name + "_Raw"] = raw

        predictions[name] = np.maximum(raw, 0)

        for constraint, pred in [
            ("Raw", raw),
            ("Nonnegative", np.maximum(raw, 0)),
        ]:

            rows.append({
                "Model": name,
                "Constraint": constraint,
                **metrics(vy, pred),
            })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUT / "validation_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "validation_predictions.csv",
        index=False,
    )

    # ==================================================
    # OUTLIER INFLUENCE
    # ==================================================

    # El temporary exclusion lel diagnosis bas
    # El final model hayfdal trained 3ala kol el data

    preprocessor = final[:-1]

    Xt = preprocessor.transform(X)
    Vt = preprocessor.transform(V)

    original_model = final.steps[-1][1]

    full_model = clone(original_model)

    full_model.fit(Xt, y)

    full_pred = np.maximum(
        full_model.predict(Vt), 0
    )

    mask = y.to_numpy() != 5400

    diagnostic = clone(original_model)

    diagnostic.fit(
        Xt[mask],
        y.iloc[np.flatnonzero(mask)],
    )

    diagnostic_pred = np.maximum(
        diagnostic.predict(Vt), 0
    )

    change = np.abs(
        full_pred - diagnostic_pred
    )

    influence = {
        "MAE_With_Outlier": metrics(
            vy, full_pred
        )["MAE"],
        "MAE_Without_Outlier": metrics(
            vy, diagnostic_pred
        )["MAE"],
        "MeanPredictionChange": float(
            change.mean()
        ),
        "P95PredictionChange": float(
            np.percentile(change, 95)
        ),
        "MaximumPredictionChange": float(
            change.max()
        ),
        "RefitMaximumDifference": float(
            np.abs(
                full_pred - predictions["Tuned_Linear"]
            ).max()
        ),
    }

    pd.DataFrame([influence]).to_csv(
        OUT / "outlier_influence.csv",
        index=False,
    )

    # ==================================================
    # GRAPHS
    # ==================================================

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        summary["Configuration"].astype(str),
        summary["CV_MAE"],
    )

    ax.set_xlabel("Configuration")
    ax.set_ylabel("Mean CV MAE")
    ax.set_title("Linear Regression Grid Search")

    fig.tight_layout()

    fig.savefig(
        figures / "grid_search_mae.png",
        dpi=200,
    )

    plt.close(fig)

    plot_data = comparison[
        comparison["Constraint"] == "Nonnegative"
    ]

    for metric in ["MAE", "RMSE", "R2"]:

        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(
            plot_data["Model"],
            plot_data[metric],
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3,
        )

        ax.set_title(
            f"Linear Regression - {metric}"
        )

        ax.margins(y=0.15)

        fig.tight_layout()

        fig.savefig(
            figures / f"{metric}_comparison.png",
            dpi=200,
        )

        plt.close(fig)

    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    print("\nVALIDATION COMPARISON")

    print(
        comparison[
            [
                "Model",
                "Constraint",
                "MAE",
                "RMSE",
                "R2",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nOUTLIER INFLUENCE")

    for key, value in influence.items():
        print(f"{key}: {value:.6f}")

    print(
        f"\nFinal training seconds: "
        f"{training_time:.4f}"
    )

    print("Configurations:", len(configurations))
    print("CV training runs:", len(fold_results))
    print("Original models preserved: YES")
    print("Target capping: NONE")
    print("Permanent exclusions: NONE")
    print("Test evaluation: NOT PERFORMED")
    print("LINEAR REGRESSION OPTIMIZATION COMPLETE")


if __name__ == "__main__":

    with threadpool_limits(limits=4):
        main()