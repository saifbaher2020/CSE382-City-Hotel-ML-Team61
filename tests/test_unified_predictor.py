from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from src.inference.unified_predictor import UnifiedPredictor
from src.inference.regression_predictor import RegressionPredictor

from src.classification.predict_classification import (
    predict_bookings
)

from optimized_pipeline import prepare_features

def read_json(path):

    return json.loads(
        (ROOT / path).read_text(
            encoding="utf-8-sig"
        )
    )

booking = read_json(
    "gui/shared/example_input.json"
)

backend = UnifiedPredictor()

passed = 0

def check(condition, name):

    global passed

    assert condition, name

    passed += 1

    print("PASS:", name, flush=True)

def close(actual, expected, name):

    check(
        bool(np.allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-7
        )),
        name
    )

def rejects(function, name):

    try:

        function()

    except (ValueError, TypeError):

        check(True, name)

    else:

        raise AssertionError(
            f"Invalid input accepted: {name}"
        )

# 1. Schema and lazy loading

check(
    len(backend.input_schema()["raw_required_fields"]) == 18,
    "Unified input schema"
)

check(
    backend.loaded_models() == [],
    "Lazy model loading"
)

# 2. Regression

for model in backend.available_models()["regression"]:

    result = backend.predict_regression(
        booking, model
    )

    if model == "linear_regression":

        pipeline = backend._get_model(
            "regression", model
        )

        X = prepare_features(
            "regression",
            pd.DataFrame([booking])
        )

        expected = max(
            float(pipeline.predict(X)[0]),
            0.0
        )

    else:

        original = backend._get_model("regression", model)

        expected = original.predict_one(
            booking
        )

        del original

    close(
        result["predicted_adr"],
        expected,
        f"Regression parity - {model}"
    )

    print(
        "  ADR:",
        result["predicted_adr"]
    )

# Independent historical reference ADRs, measured before PCA/LDA integration.
for model, adr in {
    "linear_regression": 83.14722177687001,
    "xgboost": 32.00973892211914,
}.items():
    close(backend.predict_regression(booking, model)["predicted_adr"],
          adr, f"Historical regression reference - {model}")

# Independently measured outlier-excluded forest references.

for weekend, expected_adr in [
    (0, 29.701697764621002),
    (1, 33.00120003734828),
]:

    sample = dict(booking)
    sample["StaysInWeekendNights"] = weekend

    close(
        backend.predict_regression(
            sample, "random_forest"
        )["predicted_adr"],
        expected_adr,
        f"Outlier-excluded RF reference - weekend={weekend}"
    )

# 3. Classification

for model in backend.available_models()["classification"]:

    result = backend.predict_classification(
        booking, model
    )

    pipeline = backend._get_model(
        "classification", model
    )

    X = prepare_features(
        "classification",
        pd.DataFrame([booking])
    )

    expected = pipeline.predict_proba(X)[0, 1]

    close(
        result["cancellation_probability"],
        expected,
        f"Classification probability - {model}"
    )

    if model != "selected_rf":

        check(
            result["is_canceled"]
            == int(expected >= 0.5),
            f"Classification evaluation threshold - {model}"
        )


class BoundaryClassifier:
    classes_ = [0, 1]

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, X):
        return np.array([[
            1 - self.probability, self.probability
        ]])

    def predict(self, X):
        return np.array([int(self.probability > 0.5)])


for model in ["baseline_dt", "baseline_rf"]:
    key = f"classification:{model}"
    original = backend._cache[key]

    try:
        for probability, expected_label in [
            (0.49, 0), (0.50, 1), (0.51, 1)
        ]:
            backend._cache[key] = BoundaryClassifier(probability)
            prediction = backend.predict_classification(booking, model)

            check(
                prediction["is_canceled"] == expected_label
                and prediction["decision_policy"] == "evaluation_threshold",
                f"Threshold boundary - {model} - {probability}"
            )
    finally:
        backend._cache[key] = original

reference = predict_bookings([booking])

selected = backend.predict_classification(booking)

close(
    selected["cancellation_probability"],
    reference.iloc[0]["CancellationProbability"],
    "Selected classification API parity"
)

close(
    selected["cancellation_probability"],
    0.37460033,
    "Awad reference probability"
)

check(
    selected["label"]
    == reference.iloc[0]["Label"],
    "Selected classification label parity"
)

# 4. Clustering

kmeans = backend.predict_clustering(
    booking, "kmeans"
)

gmm = backend.predict_clustering(
    booking, "gmm"
)

check(
    kmeans["cluster"] == 2,
    "K-Means reference cluster"
)

check(
    gmm["cluster"] == 3,
    "GMM reference cluster"
)

close(
    gmm["membership_probabilities"],
    [
        1.2937841996979564e-06,
        5.2024858927038265e-08,
        3.675709565857938e-19,
        0.9999986541909408
    ],
    "GMM reference membership"
)

close(
    sum(gmm["membership_probabilities"]),
    1.0,
    "GMM membership sums to one"
)

# 5. Unified prediction

result = backend.predict_all(booking)

check(
    set(result) == {
        "regression",
        "classification",
        "clustering"
    },
    "Unified response structure"
)

json.dumps(result, allow_nan=False)

check(
    True,
    "JSON serializable GUI response"
)

# 6. Category normalization

clean_booking = {
    key: value.strip()
    if isinstance(value, str)
    else value
    for key, value in booking.items()
}

check(
    backend._validate(clean_booking) == backend._validate(booking),
    "Clean GUI labels restore identical canonical inputs"
)

clean_result = backend.predict_all(clean_booking)
print("Original GUI prediction:", json.dumps(result), flush=True)
print("Clean GUI prediction:", json.dumps(clean_result), flush=True)

def compare_gui(actual, expected, path):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and set(actual) == set(expected),
              path + " keys")
        for key in expected:
            compare_gui(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, float):
        check(isinstance(actual, (float, int)) and bool(np.isclose(
            actual, expected, rtol=1e-8, atol=1e-9)), path)
    else:
        check(actual == expected, path)

compare_gui(clean_result, result, "Clean GUI prediction parity")


# Independent PCA/LDA references from the compatibility audit.
for model, (dimensions, probability) in {
    "lr_pca": (87, 0.688924144565693),
    "dt_pca": (87, 0.7413616391850465),
    "lr_lda": (1, 0.7394025119345055),
}.items():
    prediction = backend.predict_classification(booking, model)
    close(prediction["cancellation_probability"], probability,
          f"Amr reference probability - {model}")
    check(prediction["is_canceled"] == 1, f"Amr reference label - {model}")
    fitted = backend._get_model("classification", model)
    prepared = prepare_features("classification", pd.DataFrame(
        [backend._validate(booking, "classification")]))
    check(fitted[:-1].transform(prepared).shape == (1, dimensions),
          f"Reduced dimension - {model}")
    check(fitted is backend._get_model("classification", model),
          f"Cached reduced pipeline - {model}")
    routed = backend.predict_all(booking, classification_model=model)
    close(routed["classification"]["cancellation_probability"], probability,
          f"Unified routing - {model}")

# 7. Cache verification

check(
    len(backend.loaded_models()) == 14,
    "All 14 live model options loaded"
)

first = backend._get_model(
    "regression", "random_forest"
)

second = backend._get_model(
    "regression", "random_forest"
)

check(
    first is second,
    "Model object reused from cache"
)

# 8. Invalid inputs

missing = dict(booking)
missing.pop("Adults")

rejects(
    lambda: backend.predict_all(missing),
    "Missing required field"
)

for key, value in [
    ("Adults", -1),
    ("Children", 1.5),
    ("LeadTime", float("nan")),
    ("LeadTime", float("inf")),
    ("LeadTime", -1),
    ("ArrivalDateWeekNumber", 54),
    ("ArrivalDateDayOfMonth", 32),
    ("Meal", "INVALID"),
    ("Agent", "ABC")
]:

    invalid = dict(booking)
    invalid[key] = value

    rejects(
        lambda b=invalid: backend.predict_all(b),
        f"Reject invalid {key}: {value}"
    )

no_guests = {
    **booking,
    "Adults": 0,
    "Children": 0,
    "Babies": 0
}

rejects(
    lambda: backend.predict_all(no_guests),
    "Reject zero guests"
)

no_nights = {
    **booking,
    "StaysInWeekendNights": 0,
    "StaysInWeekNights": 0
}

rejects(
    lambda: backend.predict_all(no_nights),
    "Reject zero nights"
)

rejects(
    lambda: backend.predict_clustering(
        booking, "ward_k3"
    ),
    "Agglomerative live prediction prohibited"
)

rejects(
    lambda: backend.predict_regression(
        booking, "unknown_model"
    ),
    "Unknown model rejected"
)

# 9. Task-specific booking inputs

for task in [
    "regression",
    "classification",
    "clustering"
]:

    fields = backend.schema["task_fields"][task]

    partial = {
        key: booking[key] for key in fields
    }

    fn = getattr(backend, f"predict_{task}")

    compare_gui(fn(partial), result[task], f"Task-specific input - {task}")

print("\n===== UNIFIED EXAMPLE OUTPUT =====")

print(json.dumps(result, indent=2))

print("\n===== FINAL BACKEND TEST SUMMARY =====")

print("Total checks:", passed)
print("Passed:", passed)
print("Failed: 0")
print("Training: NO")
print("UNIFIED BACKEND TESTS PASSED")
