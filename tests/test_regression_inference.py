import sys
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src/inference")
)

sys.path.insert(
    0, str(ROOT / "src/preprocessing")
)

from regression_predictor import (
    RegressionPredictor,
    REQUIRED_FEATURES,
)

from optimized_pipeline import (
    load_optimized_development,
)

BASE = ROOT / "outputs/milestone2/regression"

OUT = BASE / "final_comparison/inference_verification_outlier_excluded"

OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "linear":
        BASE / "tuning/linear_regression"
        / "linear_optuna_free_pipeline.joblib",

    "random_forest":
        BASE / "robustness/target_treatment/exclude_5400"
        / "pipeline.joblib",

    "historical_random_forest":
        BASE / "tuning/random_forest"
        / "rf_optuna_pipeline.joblib",

    "xgboost":
        BASE / "robustness/robust_xgb_training"
        / "XGB_Huber_20/pipeline.joblib",
}

REFERENCE_MAE = {
    "linear": 14.354192041836543,
    "random_forest": 7.60927,
    "xgboost": 7.3439752883611735,
}

checks = []
metrics = []


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def check(name, condition):

    checks.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL",
    })


def expect_rejection(name, function):

    try:

        function()

    except (ValueError, TypeError):

        check(name, True)

    else:

        check(name, False)


# ==========================================
# 1. LOAD VALIDATION DATA ONLY
# ==========================================

print("=" * 65)
print("REGRESSION INFERENCE VERIFICATION")
print("=" * 65)

original_hashes = {
    name: sha256(path)
    for name, path in MODEL_PATHS.items()
}

X, y, V, vy, groups = (
    load_optimized_development("regression")
)

assert len(V) == 11284

del X, y, groups

# Nageeb el raw booking inputs
# Mesh el transformed features

raw = pd.read_csv(
    ROOT / "data/H2.csv",
    usecols=list(REQUIRED_FEATURES),
)

agents = pd.read_csv(
    ROOT / "data/H2.csv",
    usecols=["Agent"],
    dtype=str,
    keep_default_na=False,
    na_filter=False,
)

raw["Agent"] = agents["Agent"]

bookings = raw.loc[
    V.index,
    list(REQUIRED_FEATURES)
].copy()

assert bookings.index.equals(V.index)

booking = bookings.iloc[0].to_dict()

print("Validation bookings:", len(bookings))
print("Training: DISABLED")
print("Test inference: DISABLED")


# ==========================================
# 2. METRIC VERIFICATION
# ==========================================

def verify_metrics(name, predictions):

    actual = vy.to_numpy()

    mae = float(
        mean_absolute_error(actual, predictions)
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual, predictions
            )
        )
    )

    r2 = float(
        r2_score(actual, predictions)
    )

    check(
        f"{name}: correct prediction count",
        len(predictions) == len(actual),
    )

    check(
        f"{name}: finite predictions",
        np.isfinite(predictions).all(),
    )

    check(
        f"{name}: nonnegative predictions",
        (predictions >= 0).all(),
    )

    check(
        f"{name}: reference MAE reproduced",
        abs(mae - REFERENCE_MAE[name]) < 0.0001,
    )

    metrics.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "ReferenceMAE": REFERENCE_MAE[name],
        "MAEDifference":
            abs(mae - REFERENCE_MAE[name]),
    })

    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f}")


# ==========================================
# 3. LINEAR REGRESSION
# ==========================================

print("\nLINEAR REGRESSION")

pipeline = joblib.load(
    MODEL_PATHS["linear"]
)

predicted = np.maximum(
    pipeline.predict(V),
    0,
)

verify_metrics("linear", predicted)

single = np.maximum(
    pipeline.predict(V.iloc[:1]),
    0,
)

check(
    "Linear: single prediction consistency",
    np.allclose(
        single,
        predicted[:1],
        atol=1e-6,
        rtol=1e-6,
    ),
)

del pipeline


# ==========================================
# 4. DEPLOYMENT MODEL TESTS
# ==========================================

for name in ["random_forest", "xgboost"]:

    print(f"\n{name.upper()}")

    predictor = RegressionPredictor(
        model_name=name,
        n_jobs=8,
    )

    # Net2aked en el feature preparation
    # nafs el training preparation

    prepared = predictor.prepare_input(
        bookings
    )

    try:

        pd.testing.assert_frame_equal(
            prepared,
            V,
            check_dtype=False,
        )

        check(
            f"{name}: feature preparation matches",
            True,
        )

    except AssertionError:

        check(
            f"{name}: feature preparation matches",
            False,
        )

    # Full validation prediction

    predicted = predictor.predict(
        bookings
    )

    verify_metrics(name, predicted)

    if name == "random_forest":

        saved = pd.read_csv(
            BASE / "robustness/target_treatment/exclude_5400"
            / "validation_predictions.csv"
        ).set_index("OriginalRowIndex", verify_integrity=True)

        assert len(saved) == len(bookings)

        saved = saved.loc[bookings.index]

        np.testing.assert_allclose(
            saved["ActualADR"],
            vy.to_numpy(),
            atol=1e-8,
            rtol=1e-8
        )

        check(
            "RF: saved validation predictions reproduced",
            np.allclose(
                predicted,
                saved["PredictedADR"].to_numpy(),
                atol=1e-6,
                rtol=1e-6
            )
        )

    # Single booking prediction

    single = predictor.predict_one(
        booking
    )

    check(
        f"{name}: single prediction returns float",
        isinstance(single, float),
    )

    check(
        f"{name}: single prediction consistency",
        np.isclose(
            single,
            predicted[0],
            atol=1e-5,
            rtol=1e-6,
        ),
    )

    # Small batch prediction

    small = predictor.predict(
        bookings.iloc[:100]
    )

    check(
        f"{name}: batch 100 consistency",
        np.allclose(
            small,
            predicted[:100],
            atol=1e-5,
            rtol=1e-6,
        ),
    )

    # Large batch prediction

    large = predictor.predict(
        bookings.iloc[:1000]
    )

    check(
        f"{name}: batch 1000 consistency",
        np.allclose(
            large,
            predicted[:1000],
            atol=1e-5,
            rtol=1e-6,
        ),
    )

    # Column order should not matter

    shuffled = bookings.iloc[:10][
        list(reversed(bookings.columns))
    ]

    check(
        f"{name}: column order independence",
        np.allclose(
            predictor.predict(shuffled),
            predicted[:10],
            atol=1e-5,
            rtol=1e-6,
        ),
    )

    # ======================================
    # 5. INVALID INPUT TESTS
    # ======================================

    missing = booking.copy()
    missing.pop("LeadTime")

    expect_rejection(
        f"{name}: missing feature rejected",
        lambda: predictor.predict(missing),
    )

    negative = booking.copy()
    negative["Adults"] = -1

    expect_rejection(
        f"{name}: negative guest count rejected",
        lambda: predictor.predict(negative),
    )

    fractional = booking.copy()
    fractional["Adults"] = 1.5

    expect_rejection(
        f"{name}: fractional count rejected",
        lambda: predictor.predict(fractional),
    )

    zero_guests = booking.copy()

    zero_guests.update({
        "Adults": 0,
        "Children": 0,
        "Babies": 0,
    })

    expect_rejection(
        f"{name}: zero guests rejected",
        lambda: predictor.predict(zero_guests),
    )

    zero_nights = booking.copy()

    zero_nights.update({
        "StaysInWeekendNights": 0,
        "StaysInWeekNights": 0,
    })

    expect_rejection(
        f"{name}: zero nights rejected",
        lambda: predictor.predict(zero_nights),
    )

    invalid_agent = booking.copy()
    invalid_agent["Agent"] = "invalid_agent"

    expect_rejection(
        f"{name}: invalid Agent ID rejected",
        lambda: predictor.predict(invalid_agent),
    )

    expect_rejection(
        f"{name}: empty input rejected",
        lambda: predictor.predict([]),
    )

    expect_rejection(
        f"{name}: multiple bookings rejected by predict_one",
        lambda: predictor.predict_one(
            bookings.iloc[:2]
        ),
    )

    # ======================================
    # 6. UNSEEN CATEGORY HANDLING
    # ======================================

    unknown_agent = booking.copy()
    unknown_agent["Agent"] = "999999999"

    result = predictor.predict_one(
        unknown_agent
    )

    check(
        f"{name}: unseen Agent handled",
        np.isfinite(result) and result >= 0,
    )

    missing_agent = booking.copy()
    missing_agent["Agent"] = None

    result = predictor.predict_one(
        missing_agent
    )

    check(
        f"{name}: missing Agent handled",
        np.isfinite(result) and result >= 0,
    )

    # ======================================
    # 7. VERIFY STANDARD RF MEAN AGGREGATION
    # ======================================

    if name == "random_forest":

        sample = prepared.iloc[:100]

        transformed = predictor.pipeline.named_steps[
            "preprocessor"
        ].transform(sample)

        tree_predictions = np.column_stack([
            tree.predict(transformed)
            for tree in predictor.model.estimators_
        ])

        expected = np.mean(
            tree_predictions,
            axis=1,
        )

        check(
            "RF: mean aggregation verified",
            np.allclose(
                small,
                expected,
                atol=1e-8,
                rtol=1e-8,
            ),
        )

    print(
        "Single booking predicted ADR:",
        round(single, 4),
    )

    del predictor


# ==========================================
# 8. VERIFY MODEL INTEGRITY
# ==========================================

for name, path in MODEL_PATHS.items():

    check(
        f"{name}: original artifact unchanged",
        sha256(path) == original_hashes[name],
    )


# ==========================================
# 9. SAVE RESULTS
# ==========================================

results = pd.DataFrame(checks)

results.to_csv(
    OUT / "inference_checks.csv",
    index=False,
)

pd.DataFrame(metrics).to_csv(
    OUT / "validation_metrics.csv",
    index=False,
)

passed = int(
    results["Status"].eq("PASS").sum()
)

failed = int(
    results["Status"].eq("FAIL").sum()
)

print("\n" + "=" * 65)
print("INFERENCE VERIFICATION SUMMARY")
print("=" * 65)

print("Total checks:", len(results))
print("Passed:", passed)
print("Failed:", failed)

print("Training performed: NO")
print("Test inference performed: NO")

if failed:

    print("\nFAILED CHECKS")

    print(
        results[
            results["Status"] == "FAIL"
        ].to_string(index=False)
    )

    raise SystemExit(1)

print("ALL INFERENCE CHECKS PASSED")
print("Results:", OUT)