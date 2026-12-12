import argparse
import gc
import json

from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from regression_leakage_investigation import (
    ROOT,
    BASE,
    CONFIGS,
    OFFICIAL_MODELS,
    load_optimized_development,
    booking_date_proxy,
    arrival_date,
    predictor_hash,
    build_model,
    sha256,
)

from regression_temporal_diagnostic import metrics


SEED = 42

YEAR = "ArrivalDateYear"

BASELINES = [
    "linear",
    "random_forest",
    "xgboost",
]

CANDIDATES = [
    "linear",
    "random_forest",
    "xgboost",
    "rf_without_year",
    "xgb_without_year",
    "linear_rf_hybrid",
    "linear_xgb_hybrid",
]

FAMILIES = {
    "random_forest": [
        "random_forest",
        "rf_without_year",
        "linear_rf_hybrid",
    ],
    "xgboost": [
        "xgboost",
        "xgb_without_year",
        "linear_xgb_hybrid",
    ],
}

WINDOWS = [
    (
        "Window_1",
        "2016-01-01",
        "2016-07-01",
    ),
    (
        "Window_2",
        "2016-07-01",
        "2017-01-01",
    ),
    (
        "Confirmation",
        "2017-01-01",
        None,
    ),
]

MIN_IMPROVEMENT = 0.02

ORDINARY_MAE_TOLERANCE = 0.02

PREVIOUS_ORDINARY_MAE = {
    "linear": 14.3541,
    "random_forest": 6.5462,
    "xgboost": 7.3440,
}


def make_window(X, V, cutoff, end, status):

    # Training targets lazem yeb2o
    # available abl el chronological cutoff.

    cutoff = pd.Timestamp(cutoff)

    train_dates = booking_date_proxy(X)
    val_dates = booking_date_proxy(V)

    nights = (
        X["StaysInWeekendNights"]
        + X["StaysInWeekNights"]
    )

    stay_end = (
        arrival_date(X)
        + pd.to_timedelta(nights, unit="D")
    )

    train_mask = (
        (train_dates < cutoff)
        & (stay_end < cutoff)
        & (status < cutoff)
    )

    val_mask = val_dates >= cutoff

    if end is not None:

        val_mask &= (
            val_dates < pd.Timestamp(end)
        )

    assert train_mask.sum() >= 1000
    assert val_mask.sum() >= 100

    return train_mask, val_mask


def raw_predict(name, pipeline, frame):

    # Mamno3 clipping lel residuals.
    # Residual momken yeb2a negative.

    if name == "random_forest":

        transformed = pipeline.named_steps[
            "preprocessor"
        ].transform(frame)

        forest = pipeline.named_steps["model"]

        predictions = []

        # Batch prediction 3ashan RAM.

        for start in range(
            0, len(frame), 1000
        ):

            batch = transformed[
                start:start + 1000
            ]

            tree_values = np.column_stack([
                tree.predict(batch)
                for tree in forest.estimators_
            ])

            predictions.append(
                np.median(
                    tree_values,
                    axis=1,
                )
            )

        return np.concatenate(predictions)

    return np.asarray(
        pipeline.predict(frame)
    )


def fit_and_predict(
    candidate,
    Xt,
    yt,
    Xe,
    device,
):

    full = list(Xt.columns)

    no_year = [
        f for f in full
        if f != YEAR
    ]

    start = perf_counter()

    # ====================================
    # ORIGINAL BASELINE CONFIGURATIONS
    # ====================================

    if candidate in BASELINES:

        model = build_model(
            candidate,
            full,
            yt,
            device,
        )

        model.fit(
            Xt[full],
            yt,
        )

        seconds = perf_counter() - start

        pred = raw_predict(
            candidate,
            model,
            Xe[full],
        )

        del model

    # ====================================
    # TREE MODELS WITHOUT ABSOLUTE YEAR
    # ====================================

    elif candidate in [
        "rf_without_year",
        "xgb_without_year",
    ]:

        family = (
            "random_forest"
            if candidate.startswith("rf")
            else "xgboost"
        )

        model = build_model(
            family,
            no_year,
            yt,
            device,
        )

        model.fit(
            Xt[no_year],
            yt,
        )

        seconds = perf_counter() - start

        pred = raw_predict(
            family,
            model,
            Xe[no_year],
        )

        del model

    # ====================================
    # LINEAR + NONLINEAR RESIDUAL MODEL
    # ====================================

    elif candidate in [
        "linear_rf_hybrid",
        "linear_xgb_hybrid",
    ]:

        family = (
            "random_forest"
            if candidate == "linear_rf_hybrid"
            else "xgboost"
        )

        linear = build_model(
            "linear",
            full,
            yt,
            device,
        )

        linear.fit(
            Xt[full],
            yt,
        )

        # Residual training uses training
        # data bas, mesh evaluation targets.

        linear_train = raw_predict(
            "linear",
            linear,
            Xt[full],
        )

        residual = pd.Series(
            yt.to_numpy() - linear_train,
            index=yt.index,
            name="Residual",
        )

        # Year effect handled by linear model.
        # Tree learns corrections without year.

        correction = build_model(
            family,
            no_year,
            residual,
            device,
        )

        correction.fit(
            Xt[no_year],
            residual,
        )

        seconds = perf_counter() - start

        linear_prediction = raw_predict(
            "linear",
            linear,
            Xe[full],
        )

        residual_prediction = raw_predict(
            family,
            correction,
            Xe[no_year],
        )

        pred = (
            linear_prediction
            + residual_prediction
        )

        del linear
        del correction

    else:

        raise ValueError(candidate)

    # ADR mesh momken yeb2a negative.
    # Clipping ba3d final prediction bas.

    pred = np.maximum(
        pred,
        0,
    )

    assert len(pred) == len(Xe)
    assert np.isfinite(pred).all()

    gc.collect()

    return pred, seconds


def inspect_previous_errors():

    # Review previous saved temporal errors
    # men el run el verified.

    folder = (
        BASE
        / "temporal_diagnostic"
        / "20261212_172156_912693"
    )

    path = folder / "subgroup_errors.csv"

    if not path.exists():

        print(
            "Previous subgroup file not found."
        )

        return

    table = pd.read_csv(path)

    table = table.loc[
        table.Strategy.eq("Chronological")
        & table.Feature.eq("MarketSegment")
        & table.Count.ge(30)
    ].copy()

    table["TotalAbsoluteError"] = (
        table["MAE"] * table["Count"]
    )

    print(
        "\nPREVIOUS MARKET SEGMENT ERRORS"
    )

    for model in BASELINES:

        selected = table.loc[
            table.Model.eq(model)
        ].sort_values(
            "TotalAbsoluteError",
            ascending=False,
        ).head(5)

        print(f"\n{model}")

        print(
            selected[[
                "Group",
                "Count",
                "MAE",
                "MeanSignedError",
            ]].round(4).to_string(
                index=False
            )
        )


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

    X, y, V, vy, groups = (
        load_optimized_development(
            "regression"
        )
    )

    assert len(X) == 56354
    assert len(V) == 11284
    assert len(X.columns) == 17
    assert YEAR in X.columns

    assert X.index.equals(y.index)
    assert V.index.equals(vy.index)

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

    source = pd.read_csv(
        ROOT / "data/H2.csv",
        usecols=["ReservationStatusDate"],
    )

    status = pd.to_datetime(
        source.loc[
            X.index,
            "ReservationStatusDate",
        ],
        errors="raise",
    )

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

    print("=" * 65)
    print("TEMPORAL ROBUSTNESS INVESTIGATION")
    print("=" * 65)

    inspect_previous_errors()

    prepared = {}

    print("\nCHRONOLOGICAL WINDOWS")

    for name, cutoff, end in WINDOWS:

        a, b = make_window(
            X,
            V,
            cutoff,
            end,
            status,
        )

        Xt = X.loc[a]
        yt = y.loc[a]

        Xe = V.loc[b]
        ye = vy.loc[b]

        assert set(Xt.index).isdisjoint(
            Xe.index
        )

        assert test_indices.isdisjoint(
            Xt.index
        )

        assert test_indices.isdisjoint(
            Xe.index
        )

        overlap = np.isin(
            predictor_hash(Xt),
            predictor_hash(Xe),
        ).sum()

        assert overlap == 0

        prepared[name] = (
            Xt, yt, Xe, ye
        )

        print(
            f"{name}: "
            f"cutoff={cutoff}, "
            f"train={len(Xt)}, "
            f"evaluation={len(Xe)}, "
            f"overlap={overlap}"
        )

    assert len(
        prepared["Confirmation"][0]
    ) == 36478

    assert len(
        prepared["Confirmation"][2]
    ) == 2473

    # Evaluation windows lazem separate.

    evaluation_sets = [
        set(data[2].index)
        for data in prepared.values()
    ]

    for i in range(len(evaluation_sets)):

        for j in range(
            i + 1,
            len(evaluation_sets)
        ):

            assert evaluation_sets[i].isdisjoint(
                evaluation_sets[j]
            )

    print("\nCandidate configurations:", 7)
    print("Selection experiments:", 14)
    print("Confirmation experiments: 3 to 5")
    print("Ordinary validation: up to 2")
    print("Maximum experiments:", 21)
    print("Hyperparameter search: NO")
    print("Test inference: NO")

    if args.plan:

        # Verify model constructors
        # without model fitting.

        for family in BASELINES:

            build_model(
                family,
                list(X.columns),
                y,
                args.device,
            )

        print("\nALL PLAN CHECKS PASSED")
        print("Training performed: NO")

        return

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        BASE
        / "temporal_robustness"
        / stamp
    )

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    results = []
    predictions = []

    def evaluate(
        candidate,
        window,
        data,
    ):

        Xt, yt, Xe, ye = data

        assert test_indices.isdisjoint(
            Xt.index
        )

        assert test_indices.isdisjoint(
            Xe.index
        )

        assert set(Xt.index).isdisjoint(
            Xe.index
        )

        print(
            f"\nTRAINING: {candidate}"
            f" | {window}",
            flush=True,
        )

        pred, elapsed = fit_and_predict(
            candidate,
            Xt,
            yt,
            Xe,
            args.device,
        )

        row = {
            "Candidate": candidate,
            "Window": window,
            "TrainingRows": len(Xt),
            "EvaluationRows": len(Xe),
            "TrainingSeconds": elapsed,
            "EstimatorFits": (
                2 if candidate.endswith(
                    "_hybrid"
                ) else 1
            ),
            **metrics(ye, pred),
        }

        results.append(row)

        frame = pd.DataFrame({
            "Candidate": candidate,
            "Window": window,
            "OriginalRowIndex": Xe.index,
            "ActualADR": ye.to_numpy(),
            "PredictedADR": pred,
        })

        frame["SignedError"] = (
            frame.PredictedADR
            - frame.ActualADR
        )

        predictions.append(frame)

        pd.DataFrame(results).to_csv(
            out / "results.csv",
            index=False,
        )

        pd.concat(
            predictions,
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
            f"Fit={elapsed:.2f}s",
            flush=True,
        )

        return row

    # =====================================
    # STAGE 1: EARLIER WINDOW SELECTION
    # =====================================

    for window in [
        "Window_1",
        "Window_2",
    ]:

        for candidate in CANDIDATES:

            evaluate(
                candidate,
                window,
                prepared[window],
            )

    selection = pd.DataFrame(results)

    pivot = selection.pivot(
        index="Candidate",
        columns="Window",
        values="MAE",
    )

    pivot["MeanMAE"] = pivot.mean(
        axis=1
    )

    pivot.to_csv(
        out / "selection_comparison.csv"
    )

    chosen = {}

    for family, variants in FAMILIES.items():

        reference = pivot.loc[
            family,
            "MeanMAE",
        ]

        eligible = [family]

        for candidate in variants:

            if candidate == family:

                continue

            score = pivot.loc[
                candidate,
                "MeanMAE",
            ]

            wins_both = all(
                pivot.loc[candidate, w]
                < pivot.loc[family, w]
                for w in [
                    "Window_1",
                    "Window_2",
                ]
            )

            sufficient = (
                score <= reference
                * (1 - MIN_IMPROVEMENT)
            )

            if wins_both and sufficient:

                eligible.append(candidate)

        winner = min(
            eligible,
            key=lambda c: pivot.loc[
                c,
                "MeanMAE",
            ],
        )

        chosen[family] = winner

    # Freeze selection before confirmation.

    (out / "selected_candidates.json").write_text(
        json.dumps(
            chosen,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nSELECTION WINDOW RESULTS")

    print(
        pivot.round(4).to_string()
    )

    print("\nSELECTED CONFIGURATIONS")

    print(
        json.dumps(
            chosen,
            indent=2,
        )
    )

    # =====================================
    # STAGE 2: CONFIRMATION
    # =====================================

    confirmation_candidates = list(
        dict.fromkeys(
            BASELINES
            + list(chosen.values())
        )
    )

    confirmation = {}

    for candidate in confirmation_candidates:

        confirmation[candidate] = evaluate(
            candidate,
            "Confirmation",
            prepared["Confirmation"],
        )

    # =====================================
    # STAGE 3: ORDINARY VALIDATION GUARD
    # =====================================

    decisions = []

    for family, candidate in chosen.items():

        baseline_mae = (
            confirmation[family]["MAE"]
        )

        candidate_mae = (
            confirmation[candidate]["MAE"]
        )

        temporal_gain = (
            100 * (
                baseline_mae
                - candidate_mae
            ) / baseline_mae
        )

        passed_temporal = (
            candidate != family
            and temporal_gain >= (
                MIN_IMPROVEMENT * 100
            )
        )

        ordinary_mae = None
        ordinary_change = None
        passed_ordinary = False

        if passed_temporal:

            ordinary = evaluate(
                candidate,
                "Ordinary_Validation",
                (X, y, V, vy),
            )

            ordinary_mae = ordinary["MAE"]

            ordinary_change = (
                100 * (
                    ordinary_mae
                    / PREVIOUS_ORDINARY_MAE[
                        family
                    ]
                    - 1
                )
            )

            passed_ordinary = (
                ordinary_change
                <= (
                    ORDINARY_MAE_TOLERANCE
                    * 100
                )
            )

        if passed_temporal and passed_ordinary:

            decision = (
                "ELIGIBLE_FOR_FURTHER_VERIFICATION"
            )

        elif passed_temporal:

            decision = (
                "TEMPORAL_ALTERNATIVE_ONLY"
            )

        else:

            decision = (
                "KEEP_ORIGINAL"
            )

        decisions.append({
            "Family": family,
            "SelectedCandidate": candidate,
            "OriginalTemporalMAE": (
                baseline_mae
            ),
            "CandidateTemporalMAE": (
                candidate_mae
            ),
            "TemporalImprovementPercentage": (
                temporal_gain
            ),
            "OrdinaryValidationMAE": (
                ordinary_mae
            ),
            "OrdinaryMAEChangePercentage": (
                ordinary_change
            ),
            "Decision": decision,
        })

    decision_table = pd.DataFrame(
        decisions
    )

    decision_table.to_csv(
        out / "candidate_decisions.csv",
        index=False,
    )

    # =====================================
    # STAGE 4: ORIGINAL ARTIFACT PROTECTION
    # =====================================

    for path, expected in before.items():

        assert sha256(path) == expected, path

    result = pd.DataFrame(results)

    manifest = {
        "status": "COMPLETE",
        "experiments": len(result),
        "total_estimator_fits": int(
            result.EstimatorFits.sum()
        ),
        "total_training_seconds": float(
            result.TrainingSeconds.sum()
        ),
        "protected_files_verified": len(before),
        "selected_candidates": chosen,
        "original_artifacts_changed": False,
        "test_inference": False,
        "hyperparameter_search": False,
        "confirmation_previously_inspected": True,
        "minimum_improvement": MIN_IMPROVEMENT,
        "ordinary_mae_tolerance": (
            ORDINARY_MAE_TOLERANCE
        ),
    }

    (out / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nFINAL CONFIRMATION RESULTS")

    print(
        result.loc[
            result.Window.eq("Confirmation"),
            [
                "Candidate",
                "MAE",
                "RMSE",
                "R2",
                "MeanSignedError",
            ],
        ].round(4).to_string(
            index=False
        )
    )

    print("\nFINAL CANDIDATE DECISIONS")

    print(
        decision_table.round(4).to_string(
            index=False
        )
    )

    print("\n" + "=" * 65)
    print("TEMPORAL ROBUSTNESS COMPLETE")
    print("Experiments:", len(result))
    print(
        "Estimator fits:",
        manifest["total_estimator_fits"],
    )
    print(
        "Protected files verified:",
        len(before),
    )
    print("Original artifacts changed: NO")
    print("Test inference: NO")
    print("Results:", out)


if __name__ == "__main__":
    main()