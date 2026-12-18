import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import load_optimized_development

_, _, X_val, y_val, _ = load_optimized_development(
    "classification"
)

output = ROOT / "outputs/milestone2/dimensionality_reduction"
comparison = output / "comparison"
artifacts = ROOT / "outputs/milestone2/dimensionality_reduction/gui_artifacts"

# Read selected PCA component count
selection = json.loads(
    (output / "pca/selected_pca.json").read_text()
)

k = selection["components"]

results = pd.read_csv(
    comparison / "pca_lda_comparison.csv"
)

assert len(results) == 5

# Test each saved pipeline
for name, count in [("LR_PCA", k),
                    ("DT_PCA", k),
                    ("LR_LDA", 1)]:

    pipeline = joblib.load(artifacts / f"{name}.joblib")

    transformed = pipeline[:-1].transform(X_val)

    assert transformed.shape == (len(X_val), count)

    probabilities = pipeline.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    saved = pd.read_csv(
        comparison / f"{name}_predictions.csv"
    )

    np.testing.assert_array_equal(
        saved["OriginalRowIndex"], X_val.index
    )

    np.testing.assert_array_equal(
        saved["Actual"], y_val.to_numpy()
    )

    np.testing.assert_allclose(
        probabilities, saved["Probability"]
    )

    np.testing.assert_array_equal(
        predictions, saved["Predicted"]
    )

    score = f1_score(y_val, predictions)

    expected = results.loc[
        results["Experiment"] == name, "F1"
    ].iloc[0]

    assert np.isclose(score, expected)

    print(f"PASS: {name}, {count} features, F1={score:.4f}")

print("All validation checks passed.")