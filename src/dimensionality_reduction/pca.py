import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import (
    load_optimized_development,
    make_optimized_pipeline
)

# Load training data
X_train, y_train, _, _, _ = load_optimized_development(
    "classification"
)

# Reuse existing preprocessing
pipeline = make_optimized_pipeline(
    "classification",
    LogisticRegression(),
    dense=True
)

preprocessor = pipeline.named_steps["preprocessor"]

with threadpool_limits(limits=4):
    print("Preparing data...", flush=True)

    X_encoded = preprocessor.fit_transform(X_train)

    print("Original features:", X_train.shape[1])
    print("Encoded features:", X_encoded.shape[1])

    print("Calculating PCA...", flush=True)

    pca = PCA(random_state=42)
    pca.fit(X_encoded)

# Calculate explained variance
variance = pca.explained_variance_ratio_
cumulative = np.cumsum(variance)

for threshold in [0.80, 0.90, 0.95]:
    k = np.searchsorted(cumulative, threshold) + 1
    reduction = (1 - k / X_encoded.shape[1]) * 100

    print(
        f"{threshold:.0%} variance: {k} components, "
        f"feature reduction: {reduction:.2f}%"
    )

# Create output folder
output = ROOT / "outputs/milestone2/dimensionality_reduction/pca"
output.mkdir(parents=True, exist_ok=True)

# Save numerical results
pd.DataFrame({
    "Component": np.arange(1, len(variance) + 1),
    "ExplainedVariance": variance,
    "CumulativeVariance": cumulative
}).to_csv(output / "explained_variance.csv", index=False)

# Generate graph
plt.figure(figsize=(9, 5))
plt.plot(np.arange(1, len(cumulative) + 1), cumulative)

for threshold in [0.80, 0.90, 0.95]:
    plt.axhline(
        threshold,
        linestyle="--",
        label=f"{threshold:.0%}"
    )

plt.xlabel("Number of PCA Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(output / "explained_variance.png", dpi=200)
plt.close()

print("PCA variance analysis completed.")