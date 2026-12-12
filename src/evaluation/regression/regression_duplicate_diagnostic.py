import sys
import hashlib
import json
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0, str(ROOT / "src/preprocessing")
)

from optimized_pipeline import (
    load_optimized_development,
)

BASE = ROOT / "outputs/milestone2/regression"

FINAL = BASE / "final_comparison"

OUT = FINAL / "duplicate_pattern_diagnostic"

OUT.mkdir(parents=True, exist_ok=True)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


print("=" * 65)
print("REGRESSION DUPLICATE PATTERN DIAGNOSTIC")
print("=" * 65)

# ==================================================
# 1. LOAD TRAINING AND VALIDATION
# ==================================================

X, y, V, vy, groups = (
    load_optimized_development("regression")
)

assert len(X) == 56354
assert len(V) == 11284
assert X.shape[1] == 17

assert list(X.columns) == list(V.columns)

# Hash lel selected input features bas
# Mesh el full record wel target

train_hash = pd.util.hash_pandas_object(
    X, index=False
)

validation_hash = pd.util.hash_pandas_object(
    V, index=False
)

train_patterns = set(train_hash)

seen = validation_hash.isin(
    train_patterns
).to_numpy()

print("Training rows:", len(X))
print("Validation rows:", len(V))
print("Selected features:", X.shape[1])

print("\nVALIDATION PATTERN OVERLAP")

print("Seen bookings:", int(seen.sum()))
print("Unseen bookings:", int((~seen).sum()))

print(
    "Seen percentage:",
    round(100 * seen.mean(), 4),
)

# ==================================================
# 2. SAVED VALIDATION PREDICTIONS
# ==================================================

# Benload el saved models lel validation inference
# Mafeesh training aw new test inference

import joblib

MODEL_PATHS = {
    "Linear Regression":
        BASE / "tuning/linear_regression"
        / "linear_optuna_free_pipeline.joblib",

    "Random Forest":
        BASE / "tuning/random_forest"
        / "rf_optuna_pipeline.joblib",

    "XGBoost":
        BASE / "robustness/robust_xgb_training"
        / "XGB_Huber_20/pipeline.joblib",
}

original_hashes = {
    name: sha256(path)
    for name, path in MODEL_PATHS.items()
}

references = {
    "Linear Regression": 14.354192041836543,
    "Random Forest": 6.546156900617303,
    "XGBoost": 7.3439752883611735,
}

results = []

details = pd.DataFrame({
    "OriginalRowIndex": V.index,
    "ActualADR": vy.to_numpy(),
    "SeenDuringTraining": seen,
})

for name, path in MODEL_PATHS.items():

    pipeline = joblib.load(path)

    if name == "Random Forest":

        transformed = pipeline.named_steps[
            "preprocessor"
        ].transform(V)

        model = pipeline.named_steps["model"]

        tree_predictions = np.column_stack([
            tree.predict(transformed)
            for tree in model.estimators_
        ])

        predicted = np.median(
            tree_predictions,
            axis=1,
        )

        del tree_predictions, transformed, model

    else:

        if name == "XGBoost":

            pipeline.named_steps[
                "model"
            ].set_params(device="cpu")

        predicted = np.maximum(
            pipeline.predict(V),
            0,
        )

    assert np.isfinite(predicted).all()

    overall_mae = mean_absolute_error(
        vy, predicted
    )

    assert abs(
        overall_mae - references[name]
    ) < 0.0001

    details[name] = predicted

    for label, mask in [
        ("All", np.ones(len(V), dtype=bool)),
        ("Seen", seen),
        ("Unseen", ~seen),
    ]:

        actual = vy.to_numpy()[mask]
        prediction = predicted[mask]

        assert len(actual) > 1

        results.append({
            "Algorithm": name,
            "PatternGroup": label,
            "Rows": len(actual),
            "MAE": mean_absolute_error(
                actual, prediction
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    actual, prediction
                )
            ),
            "R2": r2_score(
                actual, prediction
            ),
        })

    del pipeline


# ==================================================
# 3. COMPARE SEEN AND UNSEEN BOOKINGS
# ==================================================

results = pd.DataFrame(results)

comparison = []

for name in MODEL_PATHS:

    subset = results[
        results["Algorithm"] == name
    ]

    seen_mae = subset.loc[
        subset["PatternGroup"] == "Seen",
        "MAE",
    ].iloc[0]

    unseen_mae = subset.loc[
        subset["PatternGroup"] == "Unseen",
        "MAE",
    ].iloc[0]

    comparison.append({
        "Algorithm": name,
        "SeenMAE": seen_mae,
        "UnseenMAE": unseen_mae,
        "MAEDifference":
            unseen_mae - seen_mae,
        "UnseenToSeenMAERatio": (
            unseen_mae / seen_mae
            if seen_mae > 0
            else np.nan
        ),
    })

comparison = pd.DataFrame(comparison)


# ==================================================
# 4. SAVE RESULTS
# ==================================================

results.to_csv(
    OUT / "pattern_group_metrics.csv",
    index=False,
)

comparison.to_csv(
    OUT / "seen_vs_unseen_comparison.csv",
    index=False,
)

details.to_csv(
    OUT / "validation_pattern_predictions.csv",
    index=False,
)

summary = {
    "TrainingRows": len(X),
    "UniqueTrainingPatterns": len(train_patterns),
    "ValidationRows": len(V),
    "SeenValidationRows": int(seen.sum()),
    "UnseenValidationRows": int((~seen).sum()),
    "SeenValidationPercentage":
        float(100 * seen.mean()),
    "InputFeatures": 17,
    "TrainingPerformed": False,
    "ValidationInferencePerformed": True,
    "TestInferencePerformed": False,
    "ModelSelectionChanged": False,
    "SplitChanged": False,
}

(OUT / "diagnostic_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)


# ==================================================
# 5. GENERATE COMPARISON GRAPHS
# ==================================================

for metric in ["MAE", "RMSE", "R2"]:

    pivot = results[
        results["PatternGroup"] != "All"
    ].pivot(
        index="Algorithm",
        columns="PatternGroup",
        values=metric,
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    ax.set_title(
        f"Seen vs Unseen Validation Patterns - {metric}"
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Algorithm")

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
        )

    ax.margins(y=0.2)

    ax.figure.tight_layout()

    ax.figure.savefig(
        OUT / f"seen_vs_unseen_{metric}.png",
        dpi=200,
    )

    plt.close(ax.figure)


# ==================================================
# 6. VERIFY ORIGINAL MODELS
# ==================================================

for name, expected in original_hashes.items():

    assert sha256(
        MODEL_PATHS[name]
    ) == expected


# ==================================================
# 7. FINAL SUMMARY
# ==================================================

print("\nPATTERN GROUP PERFORMANCE")

print(
    results.round(4).to_string(index=False)
)

print("\nSEEN VS UNSEEN COMPARISON")

print(
    comparison.round(4).to_string(index=False)
)

print("\n" + "=" * 65)
print("DUPLICATE PATTERN DIAGNOSTIC COMPLETE")
print("=" * 65)

print("Original models unchanged: YES")
print("Training performed: NO")
print("Test inference performed: NO")
print("Model selection changed: NO")
print("Graphs generated: 3")
print("Results:", OUT)