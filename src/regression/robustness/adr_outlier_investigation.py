
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Bnesta5dem el functions elly 3amalnaha abl keda
from target_treatment_experiment import (
    ROOT,
    load_optimized_development,
)

# ==================================================
# 1. LOAD TRAINING DATA
# ==================================================

# Bne7amel el data bnafs el preprocessing policy
# Hanesta5dem el training bas fel investigation

X, y, V, vy, groups = load_optimized_development(
    "regression"
)

OUT = (
    ROOT / "outputs" / "milestone2"
    / "regression" / "robustness"
    / "adr_outlier_investigation"
)

OUT.mkdir(parents=True, exist_ok=True)

assert len(X) == 56354
assert X.index.equals(y.index)
assert not set(X.index).intersection(V.index)

# Bnegama3 el features wel ADR fe table wa7ed

data = X.copy()
data["ADR"] = y

OUTLIER_INDEX = 8455

assert data.loc[OUTLIER_INDEX, "ADR"] == 5400
assert y.eq(5400).sum() == 1

outlier = data.loc[OUTLIER_INDEX]

# Kol el training records ma3ada el record elly
# e7na ben7a2e2 feeh, lel comparison bas

others = data.drop(index=OUTLIER_INDEX)

print("=" * 65)
print("ADR OUTLIER INVESTIGATION")
print("=" * 65)

print("Training rows:", len(data))
print("Outlier index:", OUTLIER_INDEX)
print("Outlier ADR:", outlier["ADR"])


# ==================================================
# 2. HIGHEST ADR VALUES
# ==================================================

# Bngeb a3la 30 ADR 3ashan nshoof
# el far2 ben 5400 wel as3ar el tanya

top30 = data.nlargest(30, "ADR")

top30.to_csv(
    OUT / "highest_30_adr.csv",
    index_label="OriginalRowIndex",
)

print("\nHIGHEST 30 TRAINING ADR VALUES")

print(
    top30[
        [
            "ADR",
            "LeadTime",
            "ReservedRoomType",
            "AgentCategory",
        ]
    ].to_string()
)

second_highest = float(others["ADR"].max())

ratio = float(outlier["ADR"]) / second_highest

print("\nHighest ADR:", outlier["ADR"])
print("Second highest ADR:", second_highest)
print("Highest / Second highest:", round(ratio, 4))


# ==================================================
# 3. IQR METHOD
# ==================================================

# Q1 howa el 25 percentile
# Q3 howa el 75 percentile
# IQR howa el far2 benhom
# El upper fence bey7aded el high outliers

Q1 = float(y.quantile(0.25))
Q3 = float(y.quantile(0.75))

IQR = Q3 - Q1

upper_fence = Q3 + 1.5 * IQR

extreme_fence = Q3 + 3 * IQR

print("\nIQR ANALYSIS")

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Upper fence:", upper_fence)
print("Extreme upper fence:", extreme_fence)

print(
    "Rows above upper fence:",
    int((y > upper_fence).sum())
)

print(
    "Rows above extreme upper fence:",
    int((y > extreme_fence).sum())
)


# ==================================================
# 4. MODIFIED Z-SCORE
# ==================================================

# El modified Z-score bey2ees el value
# be3eeda ad eh 3an el median
# Beyesta5dem el MAD badal standard deviation
# 3ashan mayet2asarsh awy bel extreme values

median = float(y.median())

MAD = float(np.median(np.abs(y - median)))

assert MAD > 0

modified_z = (
    0.6745 * (float(outlier["ADR"]) - median)
    / MAD
)

print("\nROBUST STATISTICAL ANALYSIS")

print("Median ADR:", median)
print("MAD:", MAD)
print("Modified Z-score:", round(modified_z, 4))
print("Common anomaly threshold: 3.5")


# ==================================================
# 5. COMPARE SIMILAR BOOKINGS
# ==================================================

# Hena bandawar 3ala bookings shabah el outlier
# Hanesta5dem nafs el 13 features
# Elly kanet identical fel investigation el adeem

similar_features = [
    "ArrivalDateYear",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
    "AgentCategory",
]

mask = pd.Series(True, index=others.index)

for feature in similar_features:

    value = outlier[feature]

    if pd.isna(value):
        mask &= others[feature].isna()
    else:
        mask &= (
            others[feature].eq(value).fillna(False)
        )

similar = others.loc[mask].copy()

similar.to_csv(
    OUT / "similar_bookings.csv",
    index_label="OriginalRowIndex",
)

print("\nSIMILAR TRAINING BOOKINGS")

print("Matching features:", len(similar_features))
print("Similar bookings:", len(similar))

if len(similar) > 0:

    print("Minimum ADR:", similar["ADR"].min())
    print("Median ADR:", similar["ADR"].median())
    print("Mean ADR:", similar["ADR"].mean())
    print("Maximum ADR:", similar["ADR"].max())

    print(
        "\nADR 5400 / Similar median:",
        round(
            5400 / similar["ADR"].median(), 4
        )
        if similar["ADR"].median() != 0
        else "Undefined"
    )

else:

    print("No exact matches on these 13 features.")


# ==================================================
# 6. CLOSEST TRAINING BOOKINGS
# ==================================================

# Bn2aren el outlier ma3 kol training booking
# 3ala asas kam feature identical mn el 17 features
# El ADR msh dakhla fel comparison

nearest = others.copy()

nearest["MatchingFeatures"] = 0

for feature in X.columns:

    value = outlier[feature]

    if pd.isna(value):
        matching = nearest[feature].isna()
    else:
        matching = (
            nearest[feature].eq(value).fillna(False)
        )

    nearest["MatchingFeatures"] += matching.astype(int)

# Bnesta5dem LeadTime wel date differences
# 3ashan nرتب el records elly 3andaha nafs
# 3adad el matching features

nearest["LeadTimeDifference"] = (
    nearest["LeadTime"] - outlier["LeadTime"]
).abs()

nearest["WeekDifference"] = (
    nearest["ArrivalDateWeekNumber"]
    - outlier["ArrivalDateWeekNumber"]
).abs()

nearest = nearest.sort_values(
    [
        "MatchingFeatures",
        "LeadTimeDifference",
        "WeekDifference",
    ],
    ascending=[False, True, True],
    kind="stable",
)

closest30 = nearest.head(30)

closest30.to_csv(
    OUT / "closest_30_bookings.csv",
    index_label="OriginalRowIndex",
)

print("\nCLOSEST 30 TRAINING BOOKINGS")

print(
    closest30[
        [
            "MatchingFeatures",
            "LeadTimeDifference",
            "WeekDifference",
            "ADR",
        ]
    ].to_string()
)

print(
    "\nClosest bookings median ADR:",
    closest30["ADR"].median()
)

print(
    "Closest bookings maximum ADR:",
    closest30["ADR"].max()
)


# ==================================================
# 7. SAVE INVESTIGATION SUMMARY
# ==================================================

# Bne7faz el results 3ashan nesta5demha fel report

summary = {
    "TrainingRows": len(data),
    "OutlierIndex": OUTLIER_INDEX,
    "OutlierADR": float(outlier["ADR"]),
    "MedianADR": median,
    "SecondHighestADR": second_highest,
    "HighestToSecondHighestRatio": ratio,
    "Q1": Q1,
    "Q3": Q3,
    "IQR": IQR,
    "UpperFence": upper_fence,
    "ExtremeUpperFence": extreme_fence,
    "MAD": MAD,
    "ModifiedZScore": modified_z,
    "SimilarBookings": len(similar),
    "SimilarMedianADR": similar["ADR"].median(),
    "SimilarMaximumADR": similar["ADR"].max(),
    "Closest30MedianADR": closest30["ADR"].median(),
    "Closest30MaximumADR": closest30["ADR"].max(),
}

pd.DataFrame([summary]).to_csv(
    OUT / "outlier_summary.csv",
    index=False,
)


# ==================================================
# 8. GENERATE GRAPHS
# ==================================================

# Graph 1: El distribution bel extreme value

plt.figure(figsize=(10, 5))

plt.hist(
    y,
    bins=100,
    color="steelblue",
)

plt.axvline(
    5400,
    color="red",
    linestyle="--",
    label="ADR 5400",
)

plt.xlabel("ADR")
plt.ylabel("Number of bookings")
plt.title("Original Training ADR Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "original_adr_distribution.png",
    dpi=200,
)

plt.close()


# Graph 2: El distribution men 8eer 5400
# Lel visualization bas, msh data cleaning

plt.figure(figsize=(10, 5))

plt.hist(
    others["ADR"],
    bins=60,
    color="steelblue",
)

plt.xlabel("ADR")
plt.ylabel("Number of bookings")
plt.title("Training ADR Distribution - Diagnostic View")
plt.tight_layout()

plt.savefig(
    OUT / "diagnostic_adr_distribution.png",
    dpi=200,
)

plt.close()


# Graph 3: Comparison ben a3la 30 ADR

plt.figure(figsize=(11, 5))

plt.bar(
    range(1, 31),
    top30["ADR"],
    color=["red"] + ["steelblue"] * 29,
)

plt.xlabel("ADR rank")
plt.ylabel("ADR")
plt.title("Highest 30 Training ADR Values")
plt.tight_layout()

plt.savefig(
    OUT / "highest_30_adr.png",
    dpi=200,
)

plt.close()


# Graph 4: Comparison ma3 el similar bookings

if len(similar) > 0:

    plt.figure(figsize=(10, 5))

    plt.hist(
        similar["ADR"],
        bins=30,
        color="steelblue",
    )

    plt.xlabel("ADR")
    plt.ylabel("Number of bookings")
    plt.title("ADR Distribution of Similar Bookings")

    plt.tight_layout()

    plt.savefig(
        OUT / "similar_bookings_adr.png",
        dpi=200,
    )

    plt.close()


# ==================================================
# 9. FINISH
# ==================================================

print("\n" + "=" * 65)
print("INVESTIGATION COMPLETE")
print("=" * 65)

print("Original dataset preserved.")
print("No training targets modified.")
print("No bookings permanently removed.")
print("No models trained.")
print("No test evaluation performed.")

print("\nOutputs:", OUT)
