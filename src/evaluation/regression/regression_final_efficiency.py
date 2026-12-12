import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

BASE = ROOT / "outputs/milestone2/regression"

ROBUST = BASE / "robustness"

OUT = BASE / "final_comparison"

FIGURES = OUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

sources = {}

MODELS = [
    "Linear Regression",
    "Random Forest",
    "XGBoost",
]

BATCHES = [1, 100, 1000, 11284]


# ==================================================
# 1. HELPERS
# ==================================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read(folder, filename):

    path = ROBUST / folder / filename

    assert path.is_file(), path

    sources[str(path.relative_to(ROOT))] = sha256(path)

    return pd.read_csv(path)


def one(table, **conditions):

    mask = np.ones(len(table), dtype=bool)

    for column, value in conditions.items():
        mask &= table[column].eq(value).to_numpy()

    selected = table.loc[mask]

    assert len(selected) == 1, conditions

    return selected.iloc[0]


print("=" * 65)
print("FINAL THREE-MODEL EFFICIENCY COMPARISON")
print("=" * 65)


# ==================================================
# 2. LOAD EXISTING BENCHMARKS
# ==================================================

linear_folder = "linear_efficiency_benchmark"
rf_folder = "rf_efficiency_benchmark"
xgb_folder = "xgb_efficiency_benchmark"

linear_resources = read(
    linear_folder, "model_resources.csv"
)

rf_resources = read(
    rf_folder, "model_resources.csv"
)

xgb_resources = read(
    xgb_folder, "model_resources.csv"
)

linear_latency = read(
    linear_folder, "inference_benchmark.csv"
)

rf_latency = read(
    rf_folder, "inference_benchmark.csv"
)

xgb_latency = read(
    xgb_folder, "inference_benchmark.csv"
)

linear_accuracy = read(
    linear_folder, "accuracy_verification.csv"
)

assert abs(
    linear_accuracy.iloc[0]["MAE"] - 14.3542
) < 0.0005

print("Linear prediction verification: PASSED")

L = one(
    linear_resources,
    Model="Linear Regression",
)

R = one(
    rf_resources,
    Model="Leaf_1",
)

X = one(
    xgb_resources,
    Model="XGB_Huber_20",
)


# ==================================================
# 3. RESOURCE COMPARISON
# ==================================================

# Kol el values bel MiB
# El RF column names MB bas el calculation kan MiB

resources = pd.DataFrame([
    {
        "Algorithm": "Linear Regression",
        "ModelSizeMiB": L["ModelFileSizeMiB"],
        "LoadingSeconds": L["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            L["LoadingRAMIncreaseMiB"],
    },
    {
        "Algorithm": "Random Forest",
        "ModelSizeMiB": R["ModelFileSizeMB"],
        "LoadingSeconds": R["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            R["EstimatedLoadingRAMIncreaseMB"],
    },
    {
        "Algorithm": "XGBoost",
        "ModelSizeMiB": X["ModelFileSizeMiB"],
        "LoadingSeconds": X["LoadingSeconds"],
        "LoadingRAMIncreaseMiB":
            X["EstimatedLoadingRAMIncreaseMiB"],
    },
])


# ==================================================
# 4. CPU INFERENCE COMPARISON
# ==================================================

rows = []

for size in BATCHES:

    # RF sequential lel small batches
    # Parallel lel large batches

    rf_method = (
        "Median_Sequential"
        if size <= 100
        else "Median_Parallel"
    )

    candidates = [
        (
            "Linear Regression",
            "Nonnegative",
            one(
                linear_latency,
                BatchSize=size,
            ),
        ),
        (
            "Random Forest",
            rf_method,
            one(
                rf_latency,
                Model="Leaf_1",
                Method=rf_method,
                BatchSize=size,
            ),
        ),
        (
            "XGBoost",
            "NonNegative",
            one(
                xgb_latency,
                Model="XGB_Huber_20",
                Device="cpu",
                Method="NonNegative",
                BatchSize=size,
            ),
        ),
    ]

    for name, method, result in candidates:

        latency = float(
            result["MedianLatencyMs"]
        )

        assert latency > 0

        rows.append({
            "Algorithm": name,
            "Device": "CPU",
            "Method": method,
            "BatchSize": size,
            "MedianLatencyMs": latency,
            "P95LatencyMs": result["P95LatencyMs"],
            "PredictionsPerSecond":
                size * 1000 / latency,
            "Repetitions": int(
                result.get(
                    "Repetitions",
                    result.get("Repeats", 0),
                )
            ),
        })

inference = pd.DataFrame(rows)

assert len(inference) == 12

assert not inference.duplicated(
    ["Algorithm", "BatchSize"]
).any()


# ==================================================
# 5. COMBINE ACCURACY AND EFFICIENCY
# ==================================================

test_path = OUT / "final_model_test_summary.csv"

sources[str(test_path.relative_to(ROOT))] = (
    sha256(test_path)
)

test = pd.read_csv(test_path)

assert set(test["Algorithm"]) == set(MODELS)

single = inference[
    inference["BatchSize"] == 1
][["Algorithm", "MedianLatencyMs"]].rename(
    columns={
        "MedianLatencyMs": "SinglePredictionMs"
    }
)

full = inference[
    inference["BatchSize"] == 11284
][[
    "Algorithm",
    "MedianLatencyMs",
    "PredictionsPerSecond",
]].rename(columns={
    "MedianLatencyMs": "FullBatchLatencyMs",
    "PredictionsPerSecond": "FullBatchThroughput",
})

combined = (
    test[["Algorithm", "MAE", "RMSE", "R2"]]
    .merge(resources, on="Algorithm", validate="one_to_one")
    .merge(single, on="Algorithm", validate="one_to_one")
    .merge(full, on="Algorithm", validate="one_to_one")
)

combined["EvaluationType"] = (
    "Revised test assessment"
)

assert len(combined) == 3

# Net2aked en mafish missing measurements

numeric = combined.select_dtypes(
    include="number"
)

assert np.isfinite(numeric.to_numpy()).all()


# ==================================================
# 6. SAVE FINAL TABLES
# ==================================================

resources.to_csv(
    OUT / "efficiency_comparison.csv",
    index=False,
)

inference.to_csv(
    OUT / "cpu_inference_comparison.csv",
    index=False,
)

combined.to_csv(
    OUT / "accuracy_efficiency_tradeoff.csv",
    index=False,
)


# ==================================================
# 7. RESOURCE GRAPHS
# ==================================================

colors = [
    "#64748B",
    "#2563EB",
    "#16865B",
]

for metric, title in [
    ("ModelSizeMiB", "Saved Model Size (MiB)"),
    ("LoadingSeconds", "Model Loading Time (s)"),
    ("LoadingRAMIncreaseMiB", "Loading RAM Increase (MiB)"),
]:

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        resources["Algorithm"],
        resources[metric],
        color=colors,
    )

    ax.bar_label(
        bars,
        fmt="%.4g",
        padding=4,
    )

    ax.set_title(title)

    # El log scale 3ashan el far2 kbeer
    # Ben el three models

    if (resources[metric] > 0).all():
        ax.set_yscale("log")
        ax.set_ylabel(f"{title} — log scale")
    else:
        ax.set_ylabel(title)

    ax.margins(y=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"efficiency_{metric}.png",
        dpi=200,
    )

    plt.close(fig)


# ==================================================
# 8. INFERENCE GRAPHS
# ==================================================

for metric, title in [
    ("MedianLatencyMs", "CPU Inference Latency (ms)"),
    ("PredictionsPerSecond", "CPU Inference Throughput"),
]:

    pivot = inference.pivot(
        index="BatchSize",
        columns="Algorithm",
        values=metric,
    ).reindex(
        index=BATCHES,
        columns=MODELS,
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        color=colors,
        rot=0,
    )

    ax.set_title(title)
    ax.set_ylabel(title)
    ax.set_xlabel("Batch size")

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.4g",
            padding=3,
            fontsize=8,
        )

    ax.margins(y=0.2)

    ax.figure.tight_layout()

    ax.figure.savefig(
        FIGURES / f"efficiency_{metric}.png",
        dpi=200,
    )

    plt.close(ax.figure)


# ==================================================
# 9. ACCURACY-EFFICIENCY TRADEOFF
# ==================================================

fig, ax = plt.subplots(figsize=(9, 6))

for _, row in combined.iterrows():

    ax.scatter(
        row["SinglePredictionMs"],
        row["MAE"],
        s=100,
        color=colors[
            MODELS.index(row["Algorithm"])
        ],
    )

    ax.annotate(
        row["Algorithm"],
        (
            row["SinglePredictionMs"],
            row["MAE"],
        ),
        xytext=(5, 8),
        textcoords="offset points",
    )

ax.set_xlabel("Single prediction latency (ms)")
ax.set_ylabel("Revised test MAE")
ax.set_title("Prediction Error vs CPU Latency")
ax.grid(alpha=0.2)
ax.margins(x=0.25, y=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "accuracy_efficiency_tradeoff.png",
    dpi=200,
)

plt.close(fig)


# ==================================================
# 10. VERIFICATION AND METADATA
# ==================================================

for path, expected in sources.items():

    assert sha256(ROOT / path) == expected

# Update el metadata bas
# Mesh ben8ayar model selection

selection_path = OUT / "model_selection.json"

selection = json.loads(
    selection_path.read_text(encoding="utf-8")
)

assert selection["PrimaryModel"] == (
    "Median Random Forest"
)

notes = selection.get("ImportantNotes", [])

notes = [
    note for note in notes
    if "dedicated efficiency benchmark pending"
    not in note.lower()
]

note = (
    "All three efficiency benchmarks completed. "
    "Measurements were collected in separate runs."
)

if note not in notes:
    notes.append(note)

selection["ImportantNotes"] = notes
selection["EfficiencyBenchmarkComplete"] = True

selection_path.write_text(
    json.dumps(selection, indent=4),
    encoding="utf-8",
)

metadata = {
    "Algorithms": MODELS,
    "Device": "CPU",
    "BatchSizes": BATCHES,
    "TrainingPerformed": False,
    "NewInferencePerformed": False,
    "HistoricalBenchmarkResultsReused": True,
    "SourceArtifactsUnchanged": True,
    "BenchmarkConditionsIdentical": False,
    "Notes": [
        "Benchmarks collected in separate runs.",
        "Linear Regression used 20 repetitions.",
        "RF and XGBoost used 10 repetitions.",
        "RAM increase is not peak inference memory.",
        "RF uses sequential median for small batches.",
        "RF uses parallel median for large batches.",
        "Test metrics are revised historical assessments.",
    ],
    "SourceHashes": sources,
}

(OUT / "efficiency_manifest.json").write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8",
)


# ==================================================
# 11. TERMINAL SUMMARY
# ==================================================

print("\nFINAL RESOURCE COMPARISON")

print(
    resources.round(6).to_string(index=False)
)

print("\nCPU LATENCY COMPARISON (ms)")

print(
    inference.pivot(
        index="Algorithm",
        columns="BatchSize",
        values="MedianLatencyMs",
    ).round(4).to_string()
)

print("\nACCURACY-EFFICIENCY COMPARISON")

print(
    combined[[
        "Algorithm",
        "MAE",
        "R2",
        "SinglePredictionMs",
        "ModelSizeMiB",
    ]].round(4).to_string(index=False)
)

print("\nEfficiency graphs generated: 6")
print("Source artifacts unchanged: YES")
print("Training performed: NO")
print("New inference performed: NO")
print("FINAL EFFICIENCY COMPARISON COMPLETE")