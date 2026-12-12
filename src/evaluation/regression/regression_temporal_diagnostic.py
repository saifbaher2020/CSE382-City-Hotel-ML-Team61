import argparse
import json
import gc

from datetime import datetime
from time import perf_counter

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

from regression_leakage_investigation import (
    ROOT,
    BASE,
    MODELS,
    CONFIGS,
    OFFICIAL_MODELS,
    CATEGORICAL,
    load_optimized_development,
    chronological_masks,
    booking_date_proxy,
    predictor_hash,
    build_model,
    predict,
    sha256,
)


SEED = 42

CUTOFF = pd.Timestamp("2017-01-01")

EXPECTED_EARLY = 36478
EXPECTED_LATER = 2473

PREVIOUS_MAE = {
    "linear": 18.0409,
    "random_forest": 20.5539,
    "xgboost": 20.9864,
}


def save_csv(rows, path):

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def distribution(values):

    # E7seb statistics lel distribution.

    s = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    return {
        "Count": len(s),
        "Mean": s.mean(),
        "Median": s.median(),
        "Std": s.std(),
        "Min": s.min(),
        "P05": s.quantile(0.05),
        "P25": s.quantile(0.25),
        "P75": s.quantile(0.75),
        "P95": s.quantile(0.95),
        "P99": s.quantile(0.99),
        "Max": s.max(),
    }


def categorical_values(series):

    return (
        series.astype("string")
        .fillna("__MISSING__")
    )


def categorical_drift(A, B, features):

    summary = []
    details = []

    for feature in features:

        a = categorical_values(A[feature])
        b = categorical_values(B[feature])

        pa = a.value_counts(normalize=True)
        pb = b.value_counts(normalize=True)

        categories = pa.index.union(pb.index)

        pa = pa.reindex(
            categories,
            fill_value=0,
        )

        pb = pb.reindex(
            categories,
            fill_value=0,
        )

        # TV distance:
        # 0 = nafs distribution
        # 1 = distributions mokhtalefa tamam.

        tv = float(
            0.5 * np.abs(pa - pb).sum()
        )

        unseen = ~b.isin(set(a))

        summary.append({
            "Feature": feature,
            "TrainCategories": a.nunique(),
            "EvaluationCategories": b.nunique(),
            "UnseenCategories": b[unseen].nunique(),
            "UnseenRows": int(unseen.sum()),
            "UnseenPercentage": (
                100 * unseen.mean()
            ),
            "TotalVariationDistance": tv,
        })

        for category in categories:

            details.append({
                "Feature": feature,
                "Category": category,
                "TrainPercentage": (
                    100 * pa.loc[category]
                ),
                "EvaluationPercentage": (
                    100 * pb.loc[category]
                ),
                "PercentagePointChange": (
                    100 * (
                        pb.loc[category]
                        - pa.loc[category]
                    )
                ),
            })

    return (
        pd.DataFrame(summary),
        pd.DataFrame(details),
    )


def numerical_drift(A, B, features):

    rows = []

    for feature in features:

        a = pd.to_numeric(
            A[feature],
            errors="coerce",
        ).dropna()

        b = pd.to_numeric(
            B[feature],
            errors="coerce",
        ).dropna()

        std = np.sqrt(
            (a.var() + b.var()) / 2
        )

        smd = (
            (b.mean() - a.mean()) / std
            if std > 0 else np.nan
        )

        outside = (
            (b < a.min())
            | (b > a.max())
        )

        rows.append({
            "Feature": feature,
            "TrainMean": a.mean(),
            "EvaluationMean": b.mean(),
            "TrainMedian": a.median(),
            "EvaluationMedian": b.median(),
            "TrainMin": a.min(),
            "TrainMax": a.max(),
            "EvaluationMin": b.min(),
            "EvaluationMax": b.max(),
            "StandardizedMeanDifference": smd,
            "OutsideTrainingRangeRows": (
                int(outside.sum())
            ),
            "OutsideTrainingRangePercentage": (
                100 * outside.mean()
            ),
            "TrainMissingPercentage": (
                100 * A[feature].isna().mean()
            ),
            "EvaluationMissingPercentage": (
                100 * B[feature].isna().mean()
            ),
        })

    return pd.DataFrame(rows)


def metrics(actual, prediction):

    actual = np.asarray(actual)
    prediction = np.asarray(prediction)

    error = prediction - actual
    absolute = np.abs(error)

    return {
        "MAE": mean_absolute_error(
            actual,
            prediction,
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                actual,
                prediction,
            )
        ),
        "R2": r2_score(
            actual,
            prediction,
        ),
        "MeanActualADR": actual.mean(),
        "MeanPredictedADR": prediction.mean(),
        "MeanSignedError": error.mean(),
        "MedianAbsoluteError": np.median(
            absolute
        ),
        "P95AbsoluteError": np.quantile(
            absolute,
            0.95,
        ),
        "P99AbsoluteError": np.quantile(
            absolute,
            0.99,
        ),
        "MaximumAbsoluteError": absolute.max(),
        "UnderpredictionPercentage": (
            100 * np.mean(error < 0)
        ),
        "OverpredictionPercentage": (
            100 * np.mean(error > 0)
        ),
    }


def subgroup_analysis(predictions, feature):

    rows = []

    keys = [
        "Model",
        "Strategy",
        feature,
    ]

    grouped = predictions.groupby(
        keys,
        dropna=False,
        observed=True,
    )

    for (model, strategy, group), part in grouped:

        error = part["SignedError"]

        rows.append({
            "Model": model,
            "Strategy": strategy,
            "Feature": feature,
            "Group": str(group),
            "Count": len(part),
            "MeanActualADR": (
                part["ActualADR"].mean()
            ),
            "MeanPredictedADR": (
                part["PredictedADR"].mean()
            ),
            "MAE": (
                part["AbsoluteError"].mean()
            ),
            "RMSE": np.sqrt(
                np.mean(error ** 2)
            ),
            "MeanSignedError": error.mean(),
            "SmallGroupWarning": (
                len(part) < 30
            ),
        })

    return rows


def save_figure(path):

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plan",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    args = parser.parse_args()

    # Load development data bas.
    # Mesh hanesta5dem test predictions.

    X, y, V, vy, original_groups = (
        load_optimized_development(
            "regression"
        )
    )

    assert len(X) == 56354
    assert len(V) == 11284

    features = list(X.columns)

    assert len(features) == 17

    categorical = [
        f for f in features
        if f in CATEGORICAL | {"AgentCategory"}
    ]

    numerical = [
        f for f in features
        if f not in categorical
    ]

    tr_mask, va_mask = chronological_masks(
        X, V
    )

    early_X = X.loc[tr_mask].copy()
    early_y = y.loc[tr_mask].copy()

    later_X = V.loc[va_mask].copy()
    later_y = vy.loc[va_mask].copy()

    assert len(early_X) == EXPECTED_EARLY
    assert len(later_X) == EXPECTED_LATER

    assert set(early_X.index).isdisjoint(
        later_X.index
    )

    splits = pd.read_csv(
        ROOT
        / "outputs/splits/split_assignments.csv"
    )

    test_indices = set(
        splits.loc[
            splits.Partition.eq("Test"),
            "OriginalRowIndex",
        ]
    )

    assert test_indices.isdisjoint(X.index)
    assert test_indices.isdisjoint(V.index)

    # Control training size yeb2a nafs el size.
    # Neshيل identical predictor patterns
    # men matched control pool.

    eval_hash = predictor_hash(later_X)
    train_hash = predictor_hash(X)

    matched_pool_mask = ~np.isin(
        train_hash,
        eval_hash,
    )

    matched_pool = X.loc[
        matched_pool_mask
    ]

    assert len(matched_pool) >= len(early_X)

    matched_X = matched_pool.sample(
        n=len(early_X),
        random_state=SEED,
        replace=False,
    )

    matched_y = y.loc[matched_X.index]

    assert len(matched_X) == len(early_X)

    assert set(matched_X.index).isdisjoint(
        later_X.index
    )

    early_overlap = int(
        np.isin(
            predictor_hash(early_X),
            eval_hash,
        ).sum()
    )

    matched_overlap = int(
        np.isin(
            predictor_hash(matched_X),
            eval_hash,
        ).sum()
    )

    assert early_overlap == 0
    assert matched_overlap == 0

    early_dates = booking_date_proxy(
        early_X
    )

    matched_dates = booking_date_proxy(
        matched_X
    )

    later_dates = booking_date_proxy(
        later_X
    )

    assert (early_dates < CUTOFF).all()
    assert (later_dates >= CUTOFF).all()

    print("=" * 65)
    print("REGRESSION TEMPORAL DIAGNOSTIC")
    print("=" * 65)

    print("Original training rows:", len(X))
    print("Original validation rows:", len(V))
    print("Chronological training:", len(early_X))
    print("Matched training:", len(matched_X))
    print("Common evaluation:", len(later_X))
    print("Chronological overlap:", early_overlap)
    print("Matched overlap:", matched_overlap)

    print(
        "Matched training bookings from 2017+:",
        int(
            (matched_dates >= CUTOFF).sum()
        ),
    )

    print("\nTARGET DISTRIBUTION")

    for name, target in [
        ("Chronological training", early_y),
        ("Matched training", matched_y),
        ("Later evaluation", later_y),
    ]:

        print(
            f"{name}: "
            f"mean={target.mean():.4f}, "
            f"median={target.median():.4f}, "
            f"max={target.max():.4f}"
        )

    print("\nPlanned model fits: 6")
    print("Hyperparameter search: NO")
    print("Test inference: NO")

    protected = [
        ROOT / "data/H2.csv",
        ROOT / "outputs/splits/split_assignments.csv",
        *OFFICIAL_MODELS,
        *CONFIGS.values(),
    ]

    before = {
        p: sha256(p)
        for p in protected
    }

    if args.plan:

        print("\nALL PLAN CHECKS PASSED")
        print("Training performed: NO")
        print("Files modified: NO")

        return

    # New output folder.
    # Ay previous results mesh hatet8ayar.

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        BASE
        / "temporal_diagnostic"
        / stamp
    )

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    figures = out / "figures"
    figures.mkdir()

    # =====================================
    # STAGE 1: Target and feature analysis
    # =====================================

    target_rows = []

    datasets = [
        (
            "Chronological_Training",
            early_X,
            early_y,
        ),
        (
            "Matched_Training",
            matched_X,
            matched_y,
        ),
        (
            "Later_Evaluation",
            later_X,
            later_y,
        ),
    ]

    for name, frame, target in datasets:

        target_rows.append({
            "Dataset": name,
            **distribution(target),
        })

        temporal = pd.DataFrame({
            "OriginalRowIndex": frame.index,
            "BookingMonth": (
                booking_date_proxy(frame)
                .dt.to_period("M")
                .astype(str)
                .to_numpy()
            ),
            "ADR": target.to_numpy(),
        })

        monthly = temporal.groupby(
            "BookingMonth",
            as_index=False,
        ).agg(
            Count=("ADR", "size"),
            MeanADR=("ADR", "mean"),
            MedianADR=("ADR", "median"),
        )

        monthly.to_csv(
            out / f"{name}_monthly_ADR.csv",
            index=False,
        )

    save_csv(
        target_rows,
        out / "target_distribution.csv",
    )

    cat_summary, cat_details = (
        categorical_drift(
            early_X,
            later_X,
            categorical,
        )
    )

    cat_summary.to_csv(
        out / "categorical_drift.csv",
        index=False,
    )

    cat_details.to_csv(
        out / "category_distribution_details.csv",
        index=False,
    )

    num_summary = numerical_drift(
        early_X,
        later_X,
        numerical,
    )

    num_summary.to_csv(
        out / "numerical_drift.csv",
        index=False,
    )

    print("\nCATEGORICAL DRIFT")

    print(
        cat_summary.sort_values(
            "TotalVariationDistance",
            ascending=False,
        ).round(4).to_string(
            index=False
        )
    )

    print("\nNUMERICAL DRIFT")

    columns = [
        "Feature",
        "StandardizedMeanDifference",
        "OutsideTrainingRangePercentage",
    ]

    print(
        num_summary[columns]
        .round(4)
        .to_string(index=False)
    )

    # ADR plot:
    # Plot central range for readability,
    # actual statistics use all values.

    plot_min = min(
        early_y.min(),
        later_y.min(),
    )

    plot_max = max(
        early_y.quantile(0.995),
        later_y.quantile(0.995),
    )

    bins = np.linspace(
        plot_min,
        plot_max,
        60,
    )

    plt.figure(figsize=(10, 5))

    plt.hist(
        early_y,
        bins=bins,
        density=True,
        alpha=0.5,
        label="Earlier training",
    )

    plt.hist(
        later_y,
        bins=bins,
        density=True,
        alpha=0.5,
        label="Later evaluation",
    )

    plt.xlabel("ADR")
    plt.ylabel("Density")
    plt.title(
        "ADR distribution: central range"
    )
    plt.legend()

    save_figure(
        figures / "ADR_distribution.png"
    )

    plt.figure(figsize=(9, 5))

    cat_plot = cat_summary.sort_values(
        "TotalVariationDistance"
    )

    plt.barh(
        cat_plot["Feature"],
        cat_plot["TotalVariationDistance"],
    )

    plt.xlabel("Total variation distance")
    plt.title("Categorical feature drift")

    save_figure(
        figures / "categorical_drift.png"
    )

    plt.figure(figsize=(9, 5))

    plt.barh(
        num_summary["Feature"],
        num_summary[
            "StandardizedMeanDifference"
        ],
    )

    plt.axvline(
        0,
        linestyle="--",
    )

    plt.xlabel(
        "Standardized mean difference"
    )

    plt.title("Numerical feature drift")

    save_figure(
        figures / "numerical_drift.png"
    )

    # =====================================
    # STAGE 2: Matched-size model comparison
    # =====================================

    strategies = {
        "Chronological": (
            early_X,
            early_y,
        ),
        "Matched_Size_Control": (
            matched_X,
            matched_y,
        ),
    }

    results = []
    prediction_frames = []

    subgroup_features = [
        "AgentCategory",
        "MarketSegment",
        "DistributionChannel",
        "CustomerType",
        "ReservedRoomType",
        "Meal",
        "Country",
        "ArrivalDateMonth",
        "Adults",
    ]

    for name in MODELS:

        for strategy, (Xt, yt) in (
            strategies.items()
        ):

            assert test_indices.isdisjoint(
                Xt.index
            )

            assert test_indices.isdisjoint(
                later_X.index
            )

            print(
                f"\nTRAINING: {name} | "
                f"{strategy}",
                flush=True,
            )

            pipeline = build_model(
                name,
                features,
                yt,
                args.device,
            )

            start = perf_counter()

            pipeline.fit(
                Xt[features],
                yt,
            )

            fit_seconds = (
                perf_counter() - start
            )

            prediction = predict(
                name,
                pipeline,
                later_X[features],
            )

            row = {
                "Model": name,
                "Strategy": strategy,
                "TrainingRows": len(Xt),
                "EvaluationRows": len(later_X),
                "TrainingSeconds": fit_seconds,
                **metrics(
                    later_y,
                    prediction,
                ),
            }

            results.append(row)

            frame = pd.DataFrame({
                "OriginalRowIndex": later_X.index,
                "Model": name,
                "Strategy": strategy,
                "ActualADR": later_y.to_numpy(),
                "PredictedADR": prediction,
            })

            frame["SignedError"] = (
                frame["PredictedADR"]
                - frame["ActualADR"]
            )

            frame["AbsoluteError"] = (
                frame["SignedError"].abs()
            )

            for feature in subgroup_features:

                frame[feature] = (
                    later_X[feature].to_numpy()
                )

            frame["BookingMonth"] = (
                later_dates
                .dt.to_period("M")
                .astype(str)
                .to_numpy()
            )

            frame["ADRRange"] = pd.cut(
                frame["ActualADR"],
                bins=[
                    -np.inf,
                    50,
                    100,
                    150,
                    200,
                    300,
                    np.inf,
                ],
            ).astype(str)

            unseen_any = np.zeros(
                len(later_X),
                dtype=bool,
            )

            for feature in categorical:

                known = set(
                    categorical_values(
                        Xt[feature]
                    )
                )

                unseen_any |= (
                    ~categorical_values(
                        later_X[feature]
                    ).isin(known)
                ).to_numpy(dtype=bool)

            frame["UnseenCategoryStatus"] = (
                np.where(
                    unseen_any,
                    "At_least_one_unseen",
                    "All_categories_seen",
                )
            )

            prediction_frames.append(frame)

            save_csv(
                results,
                out / "model_results.csv",
            )

            pd.concat(
                prediction_frames,
                ignore_index=True,
            ).to_csv(
                out / "predictions.csv",
                index=False,
            )

            print(
                f"MAE={row['MAE']:.4f} | "
                f"RMSE={row['RMSE']:.4f} | "
                f"R2={row['R2']:.4f} | "
                f"Bias={row['MeanSignedError']:.4f} | "
                f"Fit={fit_seconds:.2f}s",
                flush=True,
            )

            del pipeline
            gc.collect()

    result = pd.DataFrame(results)

    assert len(result) == 6

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    assert len(predictions) == (
        6 * EXPECTED_LATER
    )

    # =====================================
    # STAGE 3: Simple median baseline
    # =====================================

    baselines = []

    for strategy, (Xt, yt) in (
        strategies.items()
    ):

        constant = float(
            yt.median()
        )

        pred = np.full(
            len(later_y),
            constant,
        )

        baselines.append({
            "Strategy": strategy,
            "ConstantPrediction": constant,
            **metrics(later_y, pred),
        })

    save_csv(
        baselines,
        out / "median_baseline.csv",
    )

    # =====================================
    # STAGE 4: Subgroup error analysis
    # =====================================

    subgroup_rows = []

    for feature in (
        subgroup_features
        + [
            "BookingMonth",
            "ADRRange",
            "UnseenCategoryStatus",
        ]
    ):

        subgroup_rows.extend(
            subgroup_analysis(
                predictions,
                feature,
            )
        )

    subgroup_table = pd.DataFrame(
        subgroup_rows
    )

    subgroup_table.to_csv(
        out / "subgroup_errors.csv",
        index=False,
    )

    largest_errors = (
        predictions.sort_values(
            "AbsoluteError",
            ascending=False,
        )
        .groupby(
            ["Model", "Strategy"],
            sort=False,
        )
        .head(30)
    )

    largest_errors.to_csv(
        out / "largest_errors.csv",
        index=False,
    )

    comparison_rows = []

    for name in MODELS:

        model_rows = result.loc[
            result.Model.eq(name)
        ].set_index("Strategy")

        chronological = model_rows.loc[
            "Chronological"
        ]

        matched = model_rows.loc[
            "Matched_Size_Control"
        ]

        comparison_rows.append({
            "Model": name,
            "PreviousChronologicalMAE": (
                PREVIOUS_MAE[name]
            ),
            "NewChronologicalMAE": (
                chronological.MAE
            ),
            "ChronologicalReproductionDelta": (
                chronological.MAE
                - PREVIOUS_MAE[name]
            ),
            "MatchedControlMAE": matched.MAE,
            "MAEReductionPercentage": (
                100 * (
                    chronological.MAE
                    - matched.MAE
                ) / chronological.MAE
            ),
            "ChronologicalBias": (
                chronological.MeanSignedError
            ),
            "MatchedControlBias": (
                matched.MeanSignedError
            ),
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        out / "matched_size_comparison.csv",
        index=False,
    )

    # =====================================
    # STAGE 5: Generate final figures
    # =====================================

    for metric_name in [
        "MAE",
        "RMSE",
        "R2",
        "MeanSignedError",
    ]:

        pivot = result.pivot(
            index="Model",
            columns="Strategy",
            values=metric_name,
        )

        pivot.plot(
            kind="bar",
            figsize=(10, 5),
            rot=0,
        )

        plt.ylabel(metric_name)

        plt.title(
            f"Temporal comparison: {metric_name}"
        )

        save_figure(
            figures / f"{metric_name}_comparison.png"
        )

    for name in MODELS:

        frame = predictions.loc[
            predictions.Model.eq(name)
        ]

        plt.figure(figsize=(9, 5))

        for strategy in strategies:

            part = frame.loc[
                frame.Strategy.eq(strategy)
            ]

            plt.scatter(
                part["ActualADR"],
                part["PredictedADR"],
                s=8,
                alpha=0.3,
                label=strategy,
            )

        low = min(
            frame["ActualADR"].min(),
            frame["PredictedADR"].min(),
        )

        high = max(
            frame["ActualADR"].max(),
            frame["PredictedADR"].max(),
        )

        plt.plot(
            [low, high],
            [low, high],
            linestyle="--",
        )

        plt.xlabel("Actual ADR")
        plt.ylabel("Predicted ADR")
        plt.title(f"{name}: later bookings")
        plt.legend()

        save_figure(
            figures / f"{name}_predictions.png"
        )

    # =====================================
    # STAGE 6: Artifact verification
    # =====================================

    for path, expected in before.items():

        assert sha256(path) == expected, path

    print("\nFINAL MATCHED-SIZE COMPARISON")

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    print("\nFINAL TEMPORAL METRICS")

    columns = [
        "Model",
        "Strategy",
        "MAE",
        "RMSE",
        "R2",
        "MeanSignedError",
        "TrainingSeconds",
    ]

    print(
        result[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nMEDIAN BASELINES")

    print(
        pd.DataFrame(baselines)[[
            "Strategy",
            "ConstantPrediction",
            "MAE",
            "RMSE",
            "R2",
        ]].round(4).to_string(
            index=False
        )
    )

    manifest = {
        "status": "COMPLETE",
        "training_fits": 6,
        "chronological_training_rows": (
            len(early_X)
        ),
        "matched_training_rows": (
            len(matched_X)
        ),
        "evaluation_rows": len(later_X),
        "chronological_overlap": (
            early_overlap
        ),
        "matched_overlap": matched_overlap,
        "cutoff": str(CUTOFF.date()),
        "random_seed": SEED,
        "device_requested": args.device,
        "protected_files_verified": len(before),
        "original_artifacts_changed": False,
        "test_inference": False,
        "hyperparameter_search": False,
        "matched_control_is_forecast": False,
        "figure_count": len(
            list(figures.glob("*.png"))
        ),
    }

    (out / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("TEMPORAL DIAGNOSTIC COMPLETE")
    print("Training fits:", len(result))
    print("Protected files verified:", len(before))
    print("Original artifacts changed: NO")
    print("Test inference: NO")
    print("Results:", out)


if __name__ == "__main__":
    main()