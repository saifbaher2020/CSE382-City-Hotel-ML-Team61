import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .classification_paths import ROOT, OUTPUTS  # Support importing this helper from a GUI/backend package.
except ImportError:
    from classification_paths import ROOT, OUTPUTS  # Support running this file directly from CMD.
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
from optimized_pipeline import prepare_features


def predict_bookings(bookings, model_path=None):
    selection = json.loads((OUTPUTS / "selection" / "model_selection.json").read_text(encoding="utf-8"))
    path = Path(model_path) if model_path else ROOT / selection["pipeline_path_relative_to_classification"]
    if not path.exists():
        raise FileNotFoundError("Selected pipeline is missing. Copy the contents of the separate local model-files handover folder into the repository root.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection["pipeline_sha256"]:
        raise ValueError("The supplied model differs from the selected and tested pipeline.")
    pipeline = joblib.load(path)  # Load only the team's trusted model file; inference never retrains it.
    raw = pd.DataFrame(bookings).copy()
    raw = raw.replace({None: np.nan})  # Preserve missing values for the fitted imputers.
    X = prepare_features("classification", raw)  # Convert raw Agent/Company into AgentCategory/HasCompany using the shared policy.
    if list(X.columns) != selection["features"]:
        raise ValueError("Booking features do not match the selected model schema.")
    probability = pipeline.predict_proba(X)[:, 1]
    prediction = (probability >= selection["threshold"]).astype(int)
    return pd.DataFrame({"IsCanceled": prediction, "CancellationProbability": probability,
                         "Label": np.where(prediction == 1, "Canceled", "Not canceled")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict cancellation for a JSON list of raw booking records.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, help="Optional path to the exact selected pipeline.")
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    result = predict_bookings(records, args.model)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
