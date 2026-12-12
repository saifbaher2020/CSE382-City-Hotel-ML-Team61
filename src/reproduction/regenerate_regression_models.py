import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline,
    OPTIMIZED,
)

BASE = ROOT / "outputs/milestone2/regression"
OUT = BASE / "regenerated_models"

CONFIGS = {
    "linear":
        BASE / "tuning/linear_regression/best_config.json",

    "random_forest":
        BASE / "tuning/random_forest/best_config.json",

    "xgboost":
        BASE / "robustness/robust_xgb_training"
        / "XGB_Huber_20/config.json",
}

ORIGINAL_MODELS = {
    "linear":
        BASE / "tuning/linear_regression"
        / "linear_optuna_free_pipeline.joblib",

    "random_forest":
        BASE / "tuning/random_forest"
        / "rf_optuna_pipeline.joblib",

    "xgboost":
        BASE / "robustness/robust_xgb_training"
        / "XGB_Huber_20/pipeline.joblib",
}

REFERENCE_MAE = {
    "linear": 14.354192041836543,
    "random_forest": 6.546156900617303,
    "xgboost": 7.3439752883611735,
}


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


def build_pipeline(name, device, y):

    config = read_json(CONFIGS[name])

    if name == "linear":

        params = dict(config["params"])
        log_target = params.pop("log_target")

        assert log_target is True

        model = LinearRegression(**params)

    elif name == "random_forest":

        params = dict(config["params"])
        log_target = params.pop("log_target")

        assert log_target is False

        params.update({
            "random_state": 42,
            "n_jobs": 8,
        })

        assert params["n_estimators"] == 300
        assert params["min_samples_leaf"] == 1

        model = RandomForestRegressor(**params)

    elif name == "xgboost":

        params = dict(config["parameters"])

        params["device"] = device

        assert params["objective"] == (
            "reg:pseudohubererror"
        )

        assert params["huber_slope"] == 20

        assert np.isclose(
            params["base_score"],
            float(y.median()),
        )

        log_target = False

        model = XGBRegressor(**params)

    else:

        raise ValueError(name)

    pipeline = make_optimized_pipeline(
        "regression",
        model,
        log_target=log_target,
    )

    return pipeline, params, log_target


def predict(name, pipeline, frame):

    if name == "random_forest":

        # Median aggregation mesh mean

        transformed = pipeline.named_steps[
            "preprocessor"
        ].transform(frame)

        model = pipeline.named_steps["model"]

        predictions = np.column_stack([
            tree.predict(transformed)
            for tree in model.estimators_
        ])

        result = np.median(
            predictions,
            axis=1,
        )

    else:

        result = np.maximum(
            pipeline.predict(frame),
            0,
        )

    assert np.isfinite(result).all()

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "all",
            "linear",
            "random_forest",
            "xgboost",
        ],
        default="all",
    )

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

    selected = (
        list(CONFIGS)
        if args.model == "all"
        else [args.model]
    )

    print("=" * 65)
    print("REGRESSION MODEL REGENERATION")
    print("=" * 65)

    # Verify el original dataset wel split

    selection = read_json(
        BASE / "final_test/model_selection.json"
    )

    assert sha256(ROOT / "data/H2.csv") == (
        selection["dataset_sha256"]
    )

    assert sha256(
        ROOT / "outputs/splits/split_assignments.csv"
    ) == selection["split_sha256"]

    print("Original dataset hash: VERIFIED")
    print("Original split hash: VERIFIED")

    original_hashes = {
        name: sha256(path)
        for name, path in ORIGINAL_MODELS.items()
        if path.is_file()
    }

    X, y, V, vy, groups = (
        load_optimized_development("regression")
    )

    assert len(X) == 56354
    assert len(V) == 11284

    assert list(X.columns) == list(
        OPTIMIZED["regression"]
    )

    assert X.shape[1] == 17
    assert y.eq(5400).sum() == 1

    assert not X.index.intersection(V.index).size

    print("Training rows:", len(X))
    print("Validation rows:", len(V))
    print("Input features:", X.shape[1])
    print("ADR 5400 retained: YES")
    print("Test inference: DISABLED")

    # Mafeesh overwrite lel existing results

    if not args.plan:

        for name in selected:

            if (OUT / name).exists():

                raise FileExistsError(
                    f"Existing regeneration results: "
                    f"{OUT / name}"
                )

    results = []

    for name in selected:

        pipeline, params, log_target = (
            build_pipeline(
                name,
                args.device,
                y,
            )
        )

        print("\nModel:", name)
        print("Configuration: VERIFIED")
        print("Log target:", log_target)

        if name == "xgboost":
            print("Device:", args.device)

        if args.plan:

            print("Training: SKIPPED")

            continue

        print("Training started...", flush=True)

        start = perf_counter()

        pipeline.fit(X, y)

        training_seconds = (
            perf_counter() - start
        )

        actual_device = "cpu"

        if name == "xgboost":

            config = json.loads(
                pipeline.named_steps["model"]
                .get_booster().save_config()
            )

            actual_device = config[
                "learner"
            ]["generic_param"]["device"]

            if args.device == "cuda":

                assert actual_device.startswith(
                    "cuda"
                )

        predicted = predict(
            name, pipeline, V
        )

        mae = float(
            mean_absolute_error(vy, predicted)
        )

        rmse = float(
            np.sqrt(
                mean_squared_error(vy, predicted)
            )
        )

        r2 = float(
            r2_score(vy, predicted)
        )

        difference = abs(
            mae - REFERENCE_MAE[name]
        )

        tolerance = (
            0.10 if name == "xgboost"
            else 0.0001
        )

        status = (
            "PASS" if difference <= tolerance
            else "REVIEW"
        )

        folder = OUT / name

        folder.mkdir(
            parents=True,
            exist_ok=False,
        )

        model_path = folder / "pipeline.joblib"

        joblib.dump(
            pipeline,
            model_path,
            compress=3,
        )

        reloaded = joblib.load(model_path)

        np.testing.assert_allclose(
            predict(name, reloaded, V.iloc[:100]),
            predicted[:100],
            rtol=1e-6,
            atol=1e-6,
        )

        row = {
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "ReferenceMAE": REFERENCE_MAE[name],
            "MAEDifference": difference,
            "Tolerance": tolerance,
            "Verification": status,
            "TrainingSeconds": training_seconds,
            "TrainingRows": len(X),
            "ValidationRows": len(V),
            "Device": actual_device,
            "ModelSizeMiB":
                model_path.stat().st_size / 1024**2,
        }

        results.append(row)

        pd.DataFrame([row]).to_csv(
            folder / "validation_metrics.csv",
            index=False,
        )

        pd.DataFrame({
            "OriginalRowIndex": V.index,
            "ActualADR": vy.to_numpy(),
            "PredictedADR": predicted,
        }).to_csv(
            folder / "validation_predictions.csv",
            index=False,
        )

        metadata = {
            "Model": name,
            "Parameters": params,
            "LogTarget": log_target,
            "PredictionMethod": (
                "Median tree aggregation"
                if name == "random_forest"
                else "Nonnegative clipping"
            ),
            "SourceConfig":
                str(CONFIGS[name].relative_to(ROOT)),
            "SourceConfigSHA256":
                sha256(CONFIGS[name]),
            "ModelSHA256": sha256(model_path),
            "HyperparameterSearchPerformed": False,
            "TestEvaluated": False,
            "TrainingTargetCapped": False,
            "ADR5400Removed": False,
            "ActualDevice": actual_device,
            "Verification": status,
        }

        (folder / "manifest.json").write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8",
        )

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")
        print("Verification:", status)

    for name, expected in original_hashes.items():

        assert sha256(
            ORIGINAL_MODELS[name]
        ) == expected

    if results:

        summary = pd.DataFrame(results)

        summary.to_csv(
            OUT / f"summary_{args.model}.csv",
            index=False,
        )

        print("\nREGENERATION SUMMARY")

        print(
            summary.round(4).to_string(index=False)
        )

    print("\n" + "=" * 65)

    if args.plan:

        print("REGENERATION PLAN VERIFIED")

    else:

        print("MODEL REGENERATION COMPLETE")

    print("=" * 65)

    print(
        "Existing original models verified:",
        len(original_hashes),
    )

    print("Original models overwritten: NO")
    print("Hyperparameter search: NO")
    print("Test evaluation: NO")

    if any(
        row["Verification"] != "PASS"
        for row in results
    ):

        raise SystemExit(1)


if __name__ == "__main__":
    main()