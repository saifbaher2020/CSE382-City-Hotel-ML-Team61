import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/preprocessing"))

from optimized_pipeline import load_optimized_development

output = ROOT / "outputs/milestone2/dimensionality_reduction"
figures = output / "figures"
figures.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(output / "comparison/pca_lda_comparison.csv")

# 1. Performance comparison
df.set_index("Experiment")[["Accuracy", "F1", "ROC_AUC"]].plot(
    kind="bar", figsize=(10, 5)
)

plt.ylabel("Score")
plt.title("Classification Performance Comparison")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(figures / "performance_comparison.png", dpi=200)
plt.close()

# 2. Feature count comparison
bars = plt.bar(df["Experiment"], df["Features"])
plt.bar_label(bars)
plt.ylabel("Number of Features")
plt.title("Dimensionality Reduction Comparison")
plt.xticks(rotation=15)
plt.ylim(0, 460)
plt.tight_layout()
plt.savefig(figures / "feature_comparison.png", dpi=200)
plt.close()

# 3. PCA component selection
search = pd.read_csv(output / "pca/pca_component_search.csv")

original = df.loc[
    df["Experiment"] == "LR_Original", "CV_F1_Mean"
].iloc[0]

plt.figure(figsize=(9, 5))

plt.errorbar(
    search["Components"],
    search["CV_F1_Mean"],
    yerr=search["CV_F1_SE"],
    marker="o"
)

for _, row in search.iterrows():
    plt.annotate(
        f"{row['VarianceThreshold']:.1%}",
        (row["Components"], row["CV_F1_Mean"]),
        textcoords="offset points",
        xytext=(0, 12)
    )

plt.axhline(
    original, linestyle="--",
    label="Original Logistic Regression"
)

plt.xlabel("Number of PCA Components")
plt.ylabel("Mean CV F1")
plt.title("PCA Component Selection (1-SE Error Bars)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(figures / "pca_selection.png", dpi=200)
plt.close()

# 4. LDA class separation
_, _, X_val, y_val, _ = load_optimized_development(
    "classification"
)

pipeline = joblib.load(
    ROOT / "outputs/milestone2/dimensionality_reduction/gui_artifacts/LR_LDA.joblib"
)

projection = pipeline[:-1].transform(X_val).ravel()

plt.hist(
    projection[y_val == 0],
    bins=50, alpha=0.6, density=True,
    label="Not Canceled"
)

plt.hist(
    projection[y_val == 1],
    bins=50, alpha=0.6, density=True,
    label="Canceled"
)

plt.xlabel("LDA Component")
plt.ylabel("Density")
plt.title("LDA Class Separation")
plt.legend()
plt.tight_layout()
plt.savefig(figures / "lda_projection.png", dpi=200)
plt.close()

print("All figures generated successfully.")