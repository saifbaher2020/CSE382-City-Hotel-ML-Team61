
"""GPU XGBoost optimization using grouped training folds."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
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
    make_cv,
)


def save_json(path, value):

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    temp.replace(path)


def metrics(y, pred):

    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")

    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y, pred))
        ),
        "R2": float(r2_score(y, pred)),
    }


def main(args):

    X, y, V, vy, groups = load_optimized_development(
        "regression"
    )

    if (y < 0).any():
        raise ValueError("Negative training ADR requires review")

    if args.smoke:

        X = X.iloc[:1000]
        y = y.iloc[:1000]
        groups = groups[:1000]

        V = V.iloc[:200]
        vy = vy.iloc[:200]

    nfold = 3 if args.smoke else 5

    budget = (
        args.trials
        if args.trials is not None
        else (3 if args.smoke else 100)
    )

    # Hyperparameter search space

    space = {
        "n_estimators": (
            [10, 20, 30]
            if args.smoke
            else list(range(100, 1001, 100))
        ),
        "max_depth": [3, 12],
        "learning_rate": [0.01, 0.3],
        "subsample": [0.6, 1.0],
        "colsample_bytree": [0.5, 1.0],
        "min_child_weight": [1, 20],
        "gamma": [0.0, 5.0],
        "reg_alpha": [0.0, 10.0],
        "reg_lambda": [0.01, 20.0],
        "log_target": [False, True],
    }

    fixed = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cuda",
        "random_state": 42,
        "n_jobs": args.jobs,
        "verbosity": 1,
    }

    # Grouped cross-validation

    folds = list(
        make_cv("regression", nfold).split(X, y, groups)
    )

    coverage = np.zeros(len(X), dtype=int)

    for tr, va in folds:

        if not set(groups[tr]).isdisjoint(groups[va]):
            raise ValueError("Duplicate group crosses CV fold")

        coverage[va] += 1

    if not np.all(coverage == 1):
        raise ValueError("Invalid CV fold coverage")

    folder = (
        ROOT
        / "outputs"
        / "milestone2"
        / "regression"
        / (
            "diagnostics/xgboost_optuna_smoke"
            if args.smoke
            else "tuning/xgboost"
        )
    )

    folder.mkdir(parents=True, exist_ok=True)

    # Verify data and source consistency before resuming

    h = hashlib.sha256()

    for frame in (X, y, V, vy):

        h.update(
            pd.util.hash_pandas_object(
                frame,
                index=True,
            ).to_numpy().tobytes()
        )

    h.update(groups.tobytes())

    for tr, va in folds:

        h.update(tr.tobytes())
        h.update(va.tobytes())

    prep = (
        Path(__file__).resolve().parents[2]
        / "preprocessing"
    )

    source_files = [
        Path(__file__),
        prep / "optimized_pipeline.py",
        prep / "modeling_pipeline.py",
        prep / "preprocessor.py",
    ]

    sources = {
        p.name: hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in source_files
    }

    manifest = {
        "data_hash": h.hexdigest(),
        "sources": sources,
        "sklearn": sklearn.__version__,
        "optuna": optuna.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "xgboost": xgb.__version__,
        "folds": nfold,
        "seed": 42,
        "space": space,
        "fixed_params": fixed,
        "dense_preprocessing": True,
        "smoke": args.smoke,
        "startup_trials": 10,
        "metric": "Mean fold MAE in original ADR units",
    }

    manifest_path = folder / "manifest.json"

    if manifest_path.exists():

        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if previous != manifest:
            raise ValueError(
                "Run settings changed. Archive the existing "
                f"results before restarting: {folder}"
            )

    save_json(manifest_path, manifest)

    # Load completed fold checkpoints

    cache_path = folder / "fold_checkpoint.json"

    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    def make(params):

        params = dict(params)

        log_target = params.pop("log_target")

        model = xgb.XGBRegressor(
            **params,
            **fixed,
        )

        return make_optimized_pipeline(
            "regression",
            model,
            dense=True,
            log_target=log_target,
        )

    def check_device(pipe, log_target):

        estimator = pipe.named_steps["model"]

        if log_target:
            estimator = estimator.regressor_

        config = json.loads(
            estimator.get_booster().save_config()
        )

        device = config["learner"]["generic_param"]["device"]

        if not device.startswith("cuda"):

            raise RuntimeError(
                f"GPU training failed. Actual device: {device}"
            )

        return device

    # Persistent Optuna study

    study = optuna.create_study(
        study_name="xgb_adr",
        direction="minimize",
        storage=(
            "sqlite:///"
            + (folder / "study.db").resolve().as_posix()
        ),
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=42,
            n_startup_trials=10,
        ),
        pruner=optuna.pruners.NopPruner(),
    )

    # Evaluate standard baseline settings first

    if not study.trials:

        baseline = {
            "n_estimators": 10 if args.smoke else 100,
            "max_depth": 6,
            "learning_rate": 0.3,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "min_child_weight": 1,
            "gamma": 0.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
        }

        for log_target in (False, True):

            study.enqueue_trial({
                **baseline,
                "log_target": log_target,
            })

    # Recover interrupted trials.
    # Run only one instance of this script at a time.

    interrupted = study.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.RUNNING,),
    )

    for trial in interrupted:

        if set(trial.params) == set(space):

            study.enqueue_trial(trial.params)

        study.tell(
            trial.number,
            state=optuna.trial.TrialState.FAIL,
        )

    failed = study.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.FAIL,),
    )

    for trial in failed:

        if set(trial.params) != set(space):
            continue

        key = json.dumps(trial.params, sort_keys=True)

        if key not in cache:
            continue

        complete_trials = study.get_trials(
            deepcopy=False,
            states=(optuna.trial.TrialState.COMPLETE,),
        )

        if any(
            t.params == trial.params
            for t in complete_trials
        ):
            continue

        waiting_trials = study.get_trials(
            deepcopy=False,
            states=(optuna.trial.TrialState.WAITING,),
        )

        already_waiting = any(
            t.system_attrs.get("fixed_params") == trial.params
            for t in waiting_trials
        )

        if not already_waiting:

            study.enqueue_trial(trial.params)

    # Optimization objective

    def objective(trial):

        params = {

            "n_estimators": trial.suggest_categorical(
                "n_estimators",
                space["n_estimators"],
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                *space["max_depth"],
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                *space["learning_rate"],
                log=True,
            ),

            "subsample": trial.suggest_float(
                "subsample",
                *space["subsample"],
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                *space["colsample_bytree"],
            ),

            "min_child_weight": trial.suggest_int(
                "min_child_weight",
                *space["min_child_weight"],
            ),

            "gamma": trial.suggest_float(
                "gamma",
                *space["gamma"],
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                *space["reg_alpha"],
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                *space["reg_lambda"],
                log=True,
            ),

            "log_target": trial.suggest_categorical(
                "log_target",
                space["log_target"],
            ),
        }

        key = json.dumps(
            params,
            sort_keys=True,
        )

        done = cache.setdefault(key, {})

        print("\n" + "=" * 65, flush=True)

        print(
            f"Trial {trial.number + 1} | {params}",
            flush=True,
        )

        for i, (tr, va) in enumerate(folds):

            if str(i) in done:

                print(
                    f"Fold {i+1}/{nfold}: checkpoint reused",
                    flush=True,
                )

                continue

            print(
                f"Fold {i+1}/{nfold}: training...",
                flush=True,
            )

            pipe = make(params)

            start = perf_counter()

            pipe.fit(
                X.iloc[tr],
                y.iloc[tr],
            )

            elapsed = perf_counter() - start

            device = check_device(
                pipe,
                params["log_target"],
            )

            prediction = pipe.predict(X.iloc[va])

            row = metrics(
                y.iloc[va],
                prediction,
            )

            row["TrainingSeconds"] = elapsed
            row["Device"] = device

            done[str(i)] = row

            save_json(cache_path, cache)

            print(
                f'  MAE={row["MAE"]:.4f} '
                f'RMSE={row["RMSE"]:.4f} '
                f'R2={row["R2"]:.4f} '
                f'Seconds={elapsed:.2f} '
                f'Device={device}',
                flush=True,
            )

            del pipe

        values = pd.DataFrame([
            done[str(i)]
            for i in range(nfold)
        ])

        for name in (
            "MAE",
            "RMSE",
            "R2",
            "TrainingSeconds",
        ):

            trial.set_user_attr(
                name + "_mean",
                float(values[name].mean()),
            )

            trial.set_user_attr(
                name + "_std",
                float(values[name].std(ddof=1)),
            )

        mean_mae = float(values["MAE"].mean())

        print(
            f"Trial CV MAE: {mean_mae:.4f}",
            flush=True,
        )

        return mean_mae

    def export(study, trial=None):

        study.trials_dataframe().to_csv(
            folder / "optuna_trials.csv",
            index=False,
        )

    complete = len(
        study.get_trials(
            deepcopy=False,
            states=(optuna.trial.TrialState.COMPLETE,),
        )
    )

    print("=" * 65)
    print("XGBOOST OPTUNA OPTIMIZATION")
    print("=" * 65)

    print(f"Training rows: {len(X)}")
    print(f"Validation rows: {len(V)}")
    print(f"Grouped folds: {nfold}")
    print(f"Device: CUDA")
    print(f"Completed trials: {complete}/{budget}")
    print(f"Smoke: {args.smoke}", flush=True)

    if complete < budget:

        try:

            study.optimize(
                objective,
                n_trials=budget - complete,
                n_jobs=1,
                callbacks=[export],
            )

        finally:

            export(study)

    # Best hyperparameters

    best = study.best_trial

    export(study)

    save_json(
        folder / "best_config.json",
        {
            "params": best.params,
            "fixed_params": fixed,
            "cv_mae": best.value,
            "cv_metrics": best.user_attrs,
            "trial": best.number,
        },
    )

    best_key = json.dumps(
        best.params,
        sort_keys=True,
    )

    best_folds = cache[best_key]

    pd.DataFrame([
        {
            "Fold": i + 1,
            **best_folds[str(i)],
        }
        for i in range(nfold)
    ]).to_csv(
        folder / "best_cv_folds.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("BEST HYPERPARAMETERS")
    print("=" * 65)

    print(json.dumps(best.params, indent=2))

    print(f"Best CV MAE: {best.value:.4f}", flush=True)

    if args.benchmark:

        print("Benchmark finished. No final refit.")

        return

    # Refit selected model on complete training partition

    print("\nTraining selected XGBoost model...", flush=True)

    pipe = make(best.params)

    start = perf_counter()

    pipe.fit(X, y)

    elapsed = perf_counter() - start

    device = check_device(
        pipe,
        best.params["log_target"],
    )

    prediction = pipe.predict(V)

    result = {
        "Model": "xgb_optuna",
        "LogTarget": best.params["log_target"],
        "Device": device,
        "TrainingRows": len(X),
        "Features": X.shape[1],
        "PreparedFeatures": len(
            pipe.named_steps["preprocessor"]
            .get_feature_names_out()
        ),
        "Rows": len(V),
        "TrainingSeconds": elapsed,
        **metrics(vy, prediction),
    }

    pd.DataFrame([result]).to_csv(
        folder / "validation_metrics.csv",
        index=False,
    )

    pd.DataFrame({
        "OriginalRowIndex": V.index,
        "ActualADR": vy.to_numpy(),
        "PredictedADR": prediction,
    }).to_csv(
        folder / "validation_predictions.csv",
        index=False,
    )

    model_path = folder / "xgb_optuna_pipeline.joblib"

    joblib.dump(
        pipe,
        model_path,
        compress=3,
    )

    reloaded = joblib.load(model_path)

    np.testing.assert_allclose(
        prediction[:10],
        reloaded.predict(V.iloc[:10]),
        rtol=1e-5,
        atol=1e-5,
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION RESULTS")
    print("=" * 65)

    print(
        pd.DataFrame([result])
        .round(4)
        .to_string(index=False),
        flush=True,
    )

    print("Pipeline saved and reload verified.")
    print(f"Results: {folder}")
    print("No final test evaluation.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--trials",
        type=int,
        help="Total completed trial budget",
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Skip final validation refit",
    )

    args = parser.parse_args()

    if args.jobs < 1 or (
        args.trials is not None and args.trials < 1
    ):

        parser.error("jobs and trials must be positive")

    with threadpool_limits(limits=2):

        main(args)
