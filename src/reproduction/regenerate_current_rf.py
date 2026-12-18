import sys
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline,
)

import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("--plan", action="store_true")
args = parser.parse_args()

config_path = (
    ROOT / "outputs/milestone2/regression/robustness"
    / "target_treatment/exclude_5400/config.json"
)

config = json.loads(
    config_path.read_text(encoding="utf-8-sig")
)

X, y, V, vy, groups = load_optimized_development(
    "regression"
)

assert X.shape == (56354, 17)
assert V.shape == (11284, 17)

mask = y.eq(5400)

assert mask.sum() == 1

X_fit = X.loc[~mask].copy()
y_fit = y.loc[~mask].copy()

assert len(X_fit) == 56353
assert y_fit.max() == 510

model = RandomForestRegressor(
    **config["hyperparameters"]
)

pipeline = make_optimized_pipeline(
    task="regression",
    model=model,
    reducer=None,
    dense=False,
    log_target=False,
)

print("CURRENT RANDOM FOREST REGENERATION")
print("Training rows:", len(X_fit))
print("Validation rows:", len(V))
print("Removed ADR 5400:", int(mask.sum()))
print("Log target: False")
print("Aggregation: Mean")

if args.plan:
    print("Training: SKIPPED")
    print("CONFIGURATION VERIFIED")
    sys.exit(0)

output = (
    ROOT / "outputs/milestone2/regression"
    / "regenerated_current/random_forest/pipeline.joblib"
)

if output.exists():
    raise FileExistsError(output)

pipeline.fit(X_fit, y_fit)

predictions = pipeline.predict(V)

mae = mean_absolute_error(vy, predictions)

print("Validation MAE:", mae)
print("Reference MAE: 7.609267")

if abs(mae - 7.609267) > 0.0001:
    raise RuntimeError("Regeneration requires review")

output.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(pipeline, output, compress=3)

print("Saved:", output)
print("Original model overwritten: NO")
