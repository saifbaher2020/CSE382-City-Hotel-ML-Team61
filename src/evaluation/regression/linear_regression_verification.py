import sys
import json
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

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0, str(ROOT / "src" / "preprocessing")
)

from optimized_pipeline import (
    load_optimized_development,
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE = (
    ROOT / "outputs" / "milestone2"
    / "regression"
)

REFERENCE = (
    ROOT / "outputs" / "baselines_optimized" / "regression"
    / "linear_regression_pipeline.joblib"
)

TUNED = (
    BASE / "tuning" / "linear_regression"
    / "linear_optuna_free_pipeline.joblib"
)

TEST_PREDICTIONS = (
    BASE / "final_test" / "predictions"
    / "m2_linear_test_predictions.csv"
)

OUT = BASE / "final_linear_verification"


# ==================================================
# HELPERS
# ==================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()

    error = np.abs(actual - predicted)

    valid = actual > 0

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

        "MedianAbsoluteError": float(
            np.median(error)
        ),

        "P95AbsoluteError": float(
            np.percentile(error, 95)
        ),

        "P99AbsoluteError": float(
            np.percentile(error, 99)
        ),

        "MaximumAbsoluteError": float(
            error.max()
        ),

        "NegativePredictions": int(
            (predicted < 0).sum()
        ),

        "ErrorsAbove100": int(
            (error > 100).sum()
        ),

        "ErrorsAbove500": int(
            (error > 500).sum()
        ),

        "PositiveADRRows": int(valid.sum()),

        "Within10Pct_PositiveADR": float(
            100 * np.mean(
                error[valid] <= 0.1 * actual[valid]
            )
        ),
    }


# ==================================================
# MAIN VERIFICATION
# ==================================================

def main():

    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FINAL LINEAR REGRESSION VERIFICATION")
    print("=" * 60)

    protected = [
        REFERENCE,
        TUNED,
        TEST_PREDICTIONS,
    ]

    for path in protected:
        assert path.is_file(), path

    hashes_before = {
        str(path): sha256(path)
        for path in protected
    }

    # Nafs el development data
    # Mesh hanemel training tany

    X, y, V, vy, groups = (
        load_optimized_development("regression")
    )

    assert len(X) == 56354
    assert len(V) == 11284
    assert y.eq(5400).sum() == 1

    reference = joblib.load(REFERENCE)
    tuned = joblib.load(TUNED)

    old_wrapper = reference.named_steps["model"]
    new_wrapper = tuned.named_steps["model"]

    old_model = old_wrapper.regressor_
    new_model = new_wrapper.regressor_

    assert type(old_model).__name__ == "LinearRegression"
    assert type(new_model).__name__ == "LinearRegression"

    assert old_model.get_params() == new_model.get_params()

    assert old_wrapper.func is np.log1p
    assert new_wrapper.func is np.log1p

    assert old_wrapper.inverse_func is np.expm1
    assert new_wrapper.inverse_func is np.expm1

    print("Estimator configuration: MATCHED")
    print("Target transformation: MATCHED")

    # Net2aked en el feature names wel coefficients
    # Nafs el values

    old_features = reference.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    new_features = tuned.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    np.testing.assert_array_equal(
        old_features,
        new_features,
    )

    np.testing.assert_allclose(
        old_model.coef_,
        new_model.coef_,
        rtol=1e-6,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        old_model.intercept_,
        new_model.intercept_,
        rtol=1e-6,
        atol=1e-6,
    )

    print("Prepared feature names: MATCHED")
    print("Model coefficients: MATCHED")
    print("Model intercept: MATCHED")

    # Net2aked men el preprocessing outputs
    # 3ala train wel validation

    maximum_difference = 0.0

    for name, frame in [
        ("Training", X),
        ("Validation", V),
    ]:

        old_prepared = reference[:-1].transform(frame)
        new_prepared = tuned[:-1].transform(frame)

        if hasattr(old_prepared, "toarray"):
            old_prepared = old_prepared.toarray()

        if hasattr(new_prepared, "toarray"):
            new_prepared = new_prepared.toarray()

        np.testing.assert_allclose(
            old_prepared,
            new_prepared,
            rtol=1e-8,
            atol=1e-8,
        )

        del old_prepared, new_prepared

        old_pred = reference.predict(frame)
        new_pred = tuned.predict(frame)

        assert np.isfinite(old_pred).all()
        assert np.isfinite(new_pred).all()

        np.testing.assert_allclose(
            old_pred,
            new_pred,
            rtol=1e-6,
            atol=1e-5,
        )

        difference = float(
            np.abs(old_pred - new_pred).max()
        )

        maximum_difference = max(
            maximum_difference,
            difference,
        )

        print(
            f"{name} predictions: MATCHED"
            f" | Max difference: {difference:.8f}"
        )

    # ==================================================
    # VALIDATION RESULTS
    # ==================================================

    validation_raw = tuned.predict(V)

    validation_clipped = np.maximum(
        validation_raw, 0
    )

    # ==================================================
    # HISTORICAL TEST RESULTS
    # ==================================================

    # Bnesta5dem el predictions el adeema
    # Mesh ben3eed el test 3ashan ne5tar model

    test = pd.read_csv(TEST_PREDICTIONS)

    required = {
        "OriginalRowIndex",
        "ActualADR",
        "PredictedADR",
    }

    assert required.issubset(test.columns)

    assert len(test) == 11261
    assert test["OriginalRowIndex"].is_unique

    actual = test["ActualADR"].to_numpy()
    original_pred = test["PredictedADR"].to_numpy()

    assert (actual >= 0).all()

    original_metrics = metrics(
        actual,
        original_pred,
    )

    assert abs(
        original_metrics["MAE"] - 14.2315
    ) < 0.0005

    assert abs(
        original_metrics["RMSE"] - 20.6956
    ) < 0.0005

    assert abs(
        original_metrics["R2"] - 0.7124
    ) < 0.0005

    print("Original test metrics: VERIFIED")

    constrained_pred = np.maximum(
        original_pred, 0
    )

    rows = [
        {
            "Dataset": "Validation",
            "Constraint": "Raw",
            "Source": "Verified tuned model",
            **metrics(vy, validation_raw),
        },
        {
            "Dataset": "Validation",
            "Constraint": "Nonnegative",
            "Source": "Verified tuned model",
            **metrics(vy, validation_clipped),
        },
        {
            "Dataset": "Test",
            "Constraint": "Raw",
            "Source": "Original historical predictions",
            **original_metrics,
        },
        {
            "Dataset": "Test",
            "Constraint": "Nonnegative",
            "Source": "Postprocessed historical predictions",
            **metrics(actual, constrained_pred),
        },
    ]

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "final_metrics.csv",
        index=False,
    )

    pd.DataFrame({
        "OriginalRowIndex": test["OriginalRowIndex"],
        "ActualADR": actual,
        "OriginalPrediction": original_pred,
        "NonnegativePrediction": constrained_pred,
    }).to_csv(
        OUT / "historical_test_comparison.csv",
        index=False,
    )

    # ==================================================
    # FINAL INTEGRITY VERIFICATION
    # ==================================================

    for path in protected:

        assert sha256(path) == hashes_before[str(path)]

    verification = {
        "EstimatorParametersMatched": True,
        "FeatureNamesMatched": True,
        "CoefficientsMatched": True,
        "DevelopmentPreprocessingMatched": True,
        "DevelopmentPredictionsMatched": True,
        "MaximumDevelopmentPredictionDifference":
            maximum_difference,
        "HistoricalTestRows": len(test),
        "HistoricalTestMetricsVerified": True,
        "NewTestInferencePerformed": False,
        "TrainingPerformed": False,
        "OriginalArtifactsPreserved": True,
        "SourceHashes": hashes_before,
    }

    (OUT / "verification.json").write_text(
        json.dumps(verification, indent=4),
        encoding="utf-8",
    )

    print("\nFINAL LINEAR REGRESSION RESULTS")

    columns = [
        "Dataset",
        "Constraint",
        "MAE",
        "RMSE",
        "R2",
        "NegativePredictions",
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOriginal artifacts preserved: YES")
    print("New training performed: NO")
    print("New test inference performed: NO")
    print("LINEAR REGRESSION VERIFICATION COMPLETE")


if __name__ == "__main__":

    with threadpool_limits(limits=4):
        main()