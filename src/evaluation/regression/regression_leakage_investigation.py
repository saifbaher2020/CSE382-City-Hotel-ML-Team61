import argparse
import hashlib
import json
import sys

from pathlib import Path
from time import perf_counter
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0, str(ROOT / "src/preprocessing")
)

from optimized_pipeline import (
    load_optimized_development,
)

from modeling_pipeline import CATEGORICAL
from preprocessor import create_preprocessor


BASE = ROOT / "outputs/milestone2/regression"

MODELS = [
    "linear",
    "random_forest",
    "xgboost",
]

# Features commercial momken timing beta3ha
# yekoon uncertain 3and initial booking.

SENSITIVE = [
    "AgentCategory",
    "MarketSegment",
    "DistributionChannel",
    "CustomerType",
]

CONFIGS = {
    "linear":
        BASE / "tuning/linear_regression/best_config.json",

    "random_forest":
        BASE / "tuning/random_forest/best_config.json",

    "xgboost":
        BASE / "robustness/robust_xgb_training"
        / "XGB_Huber_20/config.json",
}

OFFICIAL_MODELS = [
    BASE / "tuning/linear_regression"
    / "linear_optuna_free_pipeline.joblib",

    BASE / "tuning/random_forest"
    / "rf_optuna_pipeline.joblib",

    BASE / "robustness/robust_xgb_training"
    / "XGB_Huber_20/pipeline.joblib",
]


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def predictor_hash(frame):

    return pd.util.hash_pandas_object(
        frame,
        index=False,
    ).to_numpy()


def build_model(name, features, y, device):

    # Nafs final hyperparameters men 8eir tuning.

    config = read_json(CONFIGS[name])

    if name == "linear":

        params = dict(config["params"])
        log_target = params.pop("log_target")

        estimator = LinearRegression(**params)

    elif name == "random_forest":

        params = dict(config["params"])
        log_target = params.pop("log_target")

        params.update({
            "random_state": 42,
            "n_jobs": 8,
        })

        estimator = RandomForestRegressor(
            **params
        )

    elif name == "xgboost":

        params = dict(config["parameters"])

        # Base score yet7seb men training
        # beta3 kol experiment bas.

        params.update({
            "device": device,
            "base_score": float(y.median()),
        })

        estimator = XGBRegressor(**params)

        log_target = False

    else:

        raise ValueError(name)

    categorical = [
        f for f in features
        if f in CATEGORICAL | {"AgentCategory"}
    ]

    numerical = [
        f for f in features
        if f not in categorical
    ]

    preprocessor = create_preprocessor(
        numerical,
        categorical,
    )

    if log_target:

        estimator = TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def predict(name, pipeline, frame):

    # Random Forest final model
    # byesta5dem median aggregation.

    if name == "random_forest":

        transformed = pipeline.named_steps[
            "preprocessor"
        ].transform(frame)

        model = pipeline.named_steps["model"]

        values = np.column_stack([
            tree.predict(transformed)
            for tree in model.estimators_
        ])

        predictions = np.median(
            values,
            axis=1,
        )

    else:

        predictions = pipeline.predict(frame)

    predictions = np.maximum(
        predictions,
        0,
    )

    assert np.isfinite(predictions).all()

    return predictions


def arrival_date(frame):

    months = pd.to_datetime(
        frame["ArrivalDateMonth"],
        format="%B",
    ).dt.month

    return pd.to_datetime({
        "year": frame["ArrivalDateYear"],
        "month": months,
        "day": frame["ArrivalDateDayOfMonth"],
    })


def booking_date_proxy(frame):

    return (
        arrival_date(frame)
        - pd.to_timedelta(
            frame["LeadTime"],
            unit="D",
        )
    )


def chronological_masks(X, V):

    cutoff = pd.Timestamp("2017-01-01")

    # Arrival + planned nights proxy
    # lel end of stay.

    nights = (
        X["StaysInWeekendNights"]
        + X["StaysInWeekNights"]
    )

    stay_end = (
        arrival_date(X)
        + pd.to_timedelta(nights, unit="D")
    )

    # ReservationStatusDate lel audit bas.
    # Mesh feature fel model.

    source = pd.read_csv(
        ROOT / "data/H2.csv",
        usecols=["ReservationStatusDate"],
    )

    status_date = pd.to_datetime(
        source.loc[
            X.index, "ReservationStatusDate"
        ],
        errors="raise",
    )

    train_mask = (
        (stay_end < cutoff)
        & (status_date < cutoff)
        & (booking_date_proxy(X) < cutoff)
    )

    validation_mask = (
        booking_date_proxy(V) >= cutoff
    )

    assert train_mask.any()
    assert validation_mask.any()

    return train_mask, validation_mask


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    parser.add_argument(
        "--plan",
        action="store_true",
    )

    args = parser.parse_args()

    X, y, V, vy, original_groups = (
        load_optimized_development("regression")
    )

    features = list(X.columns)

    reduced = [
        f for f in features
        if f not in SENSITIVE
    ]

    assert len(features) == 17
    assert len(reduced) == 13

    assert len(X) == 56354
    assert len(V) == 11284

    assert set(X.index).isdisjoint(V.index)

    # Net2aked en el test mesh da5el
    # fe ay training aw evaluation.

    splits = pd.read_csv(
        ROOT / "outputs/splits/split_assignments.csv"
    )

    test_indices = set(
        splits.loc[
            splits.Partition.eq("Test"),
            "OriginalRowIndex",
        ]
    )

    assert test_indices.isdisjoint(X.index)
    assert test_indices.isdisjoint(V.index)

    train_hash = predictor_hash(X)
    val_hash = predictor_hash(V)

    seen = np.isin(val_hash, train_hash)

    shared_patterns = len(
        set(train_hash) & set(val_hash)
    )

    # Strict grouping 3ala selected predictors
    # mesh full original records.

    cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    folds = list(
        cv.split(X, y, train_hash)
    )

    coverage = np.zeros(len(X), dtype=int)

    print("=" * 65)
    print("ADVANCED REGRESSION LEAKAGE INVESTIGATION")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Validation rows:", len(V))
    print("Features:", len(features))
    print("Reduced features:", len(reduced))
    print("Removed features:", SENSITIVE)

    print("\nPREDICTOR OVERLAP")

    print("Shared patterns:", shared_patterns)
    print("Seen validation rows:", seen.sum())

    print(
        "Seen validation percentage:",
        round(seen.mean() * 100, 4),
    )

    print("\nSTRICT CV PLAN")

    for i, (a, b) in enumerate(folds, 1):

        overlap = len(
            set(train_hash[a])
            & set(train_hash[b])
        )

        assert overlap == 0

        coverage[b] += 1

        print(
            f"Fold {i}: "
            f"train={len(a)}, "
            f"evaluation={len(b)}, "
            f"overlap={overlap}"
        )

    assert np.all(coverage == 1)

    tr_mask, va_mask = chronological_masks(
        X, V
    )

    print("\nCHRONOLOGICAL PLAN")

    print("Cutoff: 2017-01-01")
    print("Training rows:", tr_mask.sum())
    print("Evaluation rows:", va_mask.sum())

    print("\nPlanned training fits: 24")
    print("Hyperparameter search: NO")
    print("Test inference: NO")

    # Protect el original artifacts.

    protected = [
        ROOT / "data/H2.csv",
        ROOT / "outputs/splits/split_assignments.csv",
        *OFFICIAL_MODELS,
        *CONFIGS.values(),
    ]

    before = {
        path: sha256(path)
        for path in protected
    }

    if args.plan:

        print("\nALL PLAN CHECKS PASSED")
        print("Training performed: NO")
        print("Files modified: NO")

        return

    # Output folder gedid le kol run.
    # Mesh han overwrite ay historical results.

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        BASE / "leakage_investigation" / stamp
    )

    out.mkdir(parents=True, exist_ok=False)

    results = []

    def evaluate(
        name,
        experiment,
        fold,
        Xt,
        yt,
        Xe,
        ye,
        selected,
    ):

        assert test_indices.isdisjoint(Xt.index)
        assert test_indices.isdisjoint(Xe.index)

        assert set(Xt.index).isdisjoint(
            Xe.index
        )

        pipeline = build_model(
            name,
            selected,
            yt,
            args.device,
        )

        print(
            f"\nTRAINING: {name} | "
            f"{experiment} | fold={fold}",
            flush=True,
        )

        start = perf_counter()

        pipeline.fit(
            Xt[selected],
            yt,
        )

        elapsed = perf_counter() - start

        pred = predict(
            name,
            pipeline,
            Xe[selected],
        )

        row = {
            "Model": name,
            "Experiment": experiment,
            "Fold": fold,
            "TrainingRows": len(Xt),
            "EvaluationRows": len(Xe),
            "Features": len(selected),
            "MAE": mean_absolute_error(
                ye, pred
            ),
            "RMSE": np.sqrt(
                mean_squared_error(ye, pred)
            ),
            "R2": r2_score(ye, pred),
            "TrainingSeconds": elapsed,
        }

        results.append(row)

        pd.DataFrame(results).to_csv(
            out / "experiment_results.csv",
            index=False,
        )

        print(
            f"MAE={row['MAE']:.4f} | "
            f"RMSE={row['RMSE']:.4f} | "
            f"R2={row['R2']:.4f} | "
            f"Time={elapsed:.2f}s",
            flush=True,
        )

    # =================================================
    # EXPERIMENT 1
    # Feature sensitivity
    # =================================================

    for name in MODELS:

        evaluate(
            name,
            "Full_Feature_Control",
            0,
            X, y,
            V, vy,
            features,
        )

        evaluate(
            name,
            "Reduced_Feature_Sensitivity",
            0,
            X, y,
            V, vy,
            reduced,
        )

    # =================================================
    # EXPERIMENT 2
    # Strict predictor-group cross-validation
    # =================================================

    for name in MODELS:

        for i, (a, b) in enumerate(folds, 1):

            evaluate(
                name,
                "Strict_Predictor_Group_CV",
                i,
                X.iloc[a],
                y.iloc[a],
                X.iloc[b],
                y.iloc[b],
                features,
            )

    # =================================================
    # EXPERIMENT 3
    # Chronological evaluation
    # =================================================

    for name in MODELS:

        evaluate(
            name,
            "Chronological_Evaluation",
            0,
            X.loc[tr_mask],
            y.loc[tr_mask],
            V.loc[va_mask],
            vy.loc[va_mask],
            features,
        )

    result = pd.DataFrame(results)

    assert len(result) == 24

    summary = result.groupby(
        ["Model", "Experiment"],
        sort=False,
        as_index=False,
    ).agg(
        MAE=("MAE", "mean"),
        RMSE=("RMSE", "mean"),
        R2=("R2", "mean"),
        Fits=("Fold", "count"),
        TotalTrainingSeconds=(
            "TrainingSeconds", "sum"
        ),
    )

    summary.to_csv(
        out / "experiment_summary.csv",
        index=False,
    )

    print("\nFINAL EXPERIMENT SUMMARY")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    for path, expected in before.items():

        assert sha256(path) == expected, path

    manifest = {
        "status": "COMPLETE",
        "training_fits": len(result),
        "full_features": features,
        "reduced_features": reduced,
        "chronological_cutoff": "2017-01-01",
        "device_requested": args.device,
        "official_artifacts_unchanged": True,
        "test_inference": False,
        "hyperparameter_search": False,
    }

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)

    print("INVESTIGATION COMPLETE")
    print("Training fits:", len(result))
    print("Protected files verified:", len(before))
    print("Original models changed: NO")
    print("Original dataset changed: NO")
    print("Original split changed: NO")
    print("Test inference: NO")
    print("Results:", out)


if __name__ == "__main__":
    main()