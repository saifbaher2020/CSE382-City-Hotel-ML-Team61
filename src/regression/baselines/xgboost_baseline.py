
"""XGBoost baseline comparison on development data only."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from threadpoolctl import threadpool_limits

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "preprocessing")
)

from optimized_pipeline import (
    ROOT,
    load_optimized_development,
    make_optimized_pipeline,
)


def main(smoke=False):

    # Load existing training and validation partitions
    X, y, V, vy, groups = load_optimized_development(
        "regression"
    )

    if (y < 0).any():
        raise ValueError(
            "Negative training ADR requires review "
            "before log transformation"
        )

    folder = (
        ROOT
        / "outputs"
        / "milestone2"
        / "regression"
        / (
            "diagnostics/xgboost_smoke"
            if smoke
            else "baselines/xgboost"
        )
    )

    folder.mkdir(parents=True, exist_ok=True)

    # Small dataset for smoke testing only
    if smoke:
        X = X.iloc[:1000]
        y = y.iloc[:1000]

        V = V.iloc[:200]
        vy = vy.iloc[:200]

    rows = []

    print("=" * 65)
    print("XGBOOST BASELINE")
    print("=" * 65)

    print(f"Training shape:   {X.shape}")
    print(f"Validation shape: {V.shape}")
    print(f"XGBoost version:  {xgb.__version__}")
    print("Requested device: CUDA")
    print(f"Smoke test:       {smoke}")

    configurations = [
        ("xgb_raw", False),
        ("xgb_log", True),
    ]

    model_params = {
        "n_estimators": 10 if smoke else 100,
        "max_depth": 6,
        "learning_rate": 0.3,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "min_child_weight": 1,
        "gamma": 0,
        "reg_alpha": 0,
        "reg_lambda": 1,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cuda",
        "random_state": 42,
        "n_jobs": 8,
        "verbosity": 1,
    }

    for name, log_target in configurations:

        print("\n" + "-" * 65)
        print(f"Training: {name}")
        print(f"Log target: {log_target}")
        print("-" * 65, flush=True)

        model = xgb.XGBRegressor(**model_params)

        # Reuse the optimized preprocessing pipeline.
        # Dense representation preserves encoded zero values
        # instead of treating absent sparse entries as missing.
        pipe = make_optimized_pipeline(
            "regression",
            model,
            dense=True,
            log_target=log_target,
        )

        # Training
        start = perf_counter()

        pipe.fit(X, y)

        elapsed = perf_counter() - start

        # Retrieve the fitted XGBoost estimator
        fitted_model = pipe.named_steps["model"]

        if log_target:
            fitted_model = fitted_model.regressor_

        booster_config = json.loads(
            fitted_model.get_booster().save_config()
        )

        actual_device = (
            booster_config["learner"]
            ["generic_param"]["device"]
        )

        print(f"Actual training device: {actual_device}")

        if not actual_device.startswith("cuda"):
            raise RuntimeError(
                "XGBoost did not train on the GPU."
            )

        # Validation predictions on original ADR scale
        prediction = pipe.predict(V)

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"Non-finite predictions: {name}"
            )

        # Evaluation metrics
        mae = mean_absolute_error(vy, prediction)

        rmse = np.sqrt(
            mean_squared_error(vy, prediction)
        )

        r2 = r2_score(vy, prediction)

        prepared_features = len(
            pipe.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        row = {
            "Model": name,
            "LogTarget": log_target,
            "Device": actual_device,
            "TrainingRows": len(X),
            "Features": X.shape[1],
            "PreparedFeatures": prepared_features,
            "TrainingSeconds": elapsed,
            "Rows": len(V),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }

        rows.append(row)

        # Save validation predictions
        predictions = pd.DataFrame({
            "OriginalRowIndex": V.index,
            "ActualADR": vy.to_numpy(),
            "PredictedADR": prediction,
        })

        predictions.to_csv(
            folder / f"{name}_predictions.csv",
            index=False,
        )

        # Save complete fitted pipeline
        model_path = folder / f"{name}_pipeline.joblib"

        joblib.dump(
            pipe,
            model_path,
            compress=3,
        )

        # Verify that the saved pipeline can be reloaded
        reloaded = joblib.load(model_path)

        np.testing.assert_allclose(
            prediction[:10],
            reloaded.predict(V.iloc[:10]),
            rtol=1e-5,
            atol=1e-5,
        )

        # Save training configuration
        config = {
            "model": name,
            "log_target": log_target,
            "model_params": model_params,
            "actual_device": actual_device,
            "features": list(X.columns),
            "prepared_features": prepared_features,
            "dense_preprocessing": True,
            "xgboost_version": xgb.__version__,
            "smoke": smoke,
        }

        (folder / f"{name}_config.json").write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

        # Save accumulated metrics after each model
        pd.DataFrame(rows).to_csv(
            folder / "metrics.csv",
            index=False,
        )

        print(
            pd.DataFrame([row])
            .round(4)
            .to_string(index=False),
            flush=True,
        )

        print("Pipeline saved and reload verified.")

        del reloaded
        del pipe
        del fitted_model

    print("\n" + "=" * 65)
    print("FINAL BASELINE COMPARISON")
    print("=" * 65)

    print(
        pd.DataFrame(rows)
        .round(4)
        .to_string(index=False)
    )

    print(f"\nResults: {folder}")
    print("No final test evaluation.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small wiring test only; not a baseline result",
    )

    args = parser.parse_args()

    with threadpool_limits(limits=2):
        main(args.smoke)
