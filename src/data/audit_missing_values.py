
from pathlib import Path

import pandas as pd

# ==========================================================
# STAGE 5.4 - FINAL MISSING VALUE AUDIT
# Identify literal NULL, NA, and genuinely empty cells
# ==========================================================

# ----------------------------------------------------------
# 1. Locate project files
# ----------------------------------------------------------

project_folder = Path(__file__).resolve().parents[2]  # Bn7aded makan H2.csv w folder el audit men root el project.

dataset_path = project_folder / "data" / "H2.csv"

output_folder = project_folder / "outputs" / "audit"
output_folder.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------
# 2. Read raw text without automatic missing-value parsing
# ----------------------------------------------------------

# Bn2ra kol cell ka text 3ashan neshof el NULL w NA zay ma maktoobeen bel spaces.
df_raw = pd.read_csv(
    dataset_path,
    dtype=str,
    keep_default_na=False,
    na_filter=False
)

print("=" * 65)
print("STAGE 5.4 - VERIFIED MISSING VALUE AUDIT")
print("=" * 65)

print("\nDataset rows:", len(df_raw))
print("Dataset columns:", len(df_raw.columns))

assert df_raw.shape == (79330, 31)  # Assert bywa2af el script law dimensions mesh el expected H2 dataset.

# ----------------------------------------------------------
# 3. Count each missing-value marker separately
# ----------------------------------------------------------

summary_rows = []

# Loop 3ala kol column men el 31 columns 3ashan ne3od el markers lwa7daha.
for column in df_raw.columns:

    values = df_raw[column].str.strip()  # strip bysheeel el spaces men awel w a5er el text; upper bywa7ed el case.
    normalized = values.str.upper()

    empty_count = int(values.eq("").sum())  # eq bteraga3 True law el cell matches el marker; sum bte3od el True values.
    null_count = int(normalized.eq("NULL").sum())
    na_count = int(normalized.eq("NA").sum())

    # Total flagged cells fel column = empty + literal NULL + literal NA.
    total_flagged = (
        empty_count + null_count + na_count
    )

    # Bn7faz el counts w percentage le kol feature; el denominator howa 3adad el rows.
    summary_rows.append({
        "Feature": column,
        "EmptyCells": empty_count,
        "LiteralNULL": null_count,
        "LiteralNA": na_count,
        "TotalFlagged": total_flagged,
        "FlaggedPercentage": (
            total_flagged / len(df_raw) * 100
        )
    })

summary = pd.DataFrame(summary_rows)  # Bn7awel el list of dictionaries le table w nerateb el akbar missing count awel.

summary = summary.sort_values(
    "TotalFlagged",
    ascending=False
)

# ----------------------------------------------------------
# 4. Document interpretations
# ----------------------------------------------------------

# NULL fel Agent w Company momken y3ny no associated entity, bas mesh proof.
interpretations = {
    "Company": (
        "NULL may represent no associated company. "
        "Excluded from selected model features."
    ),
    "Agent": (
        "NULL may represent no associated agent. "
        "Excluded from selected model features."
    ),
    "Country": (
        "Country is unspecified (literal NULL). "
        "Categorical imputation is applied when modeling."
    ),
    "Children": (
        "Child count is unspecified (literal NA). "
        "Numerical imputation is applied when modeling."
    )
}

# Bnerbot kol feature bel interpretation beta3ha; el ba2y no flagged values.
summary["Interpretation"] = (
    summary["Feature"]
    .map(interpretations)
    .fillna("No flagged values identified.")
)

# ----------------------------------------------------------
# 5. Display affected columns
# ----------------------------------------------------------

# Bn3red el columns el feha missing indicators bas.
affected = summary[
    summary["TotalFlagged"] > 0
]

print("\nAffected columns:")
print(
    affected[
        [
            "Feature",
            "EmptyCells",
            "LiteralNULL",
            "LiteralNA",
            "TotalFlagged",
            "FlaggedPercentage"
        ]
    ].round(2).to_string(index=False)
)

total_empty = int(summary["EmptyCells"].sum())  # El total flagged howa 3adad cells mesh unique bookings; row wa7ed momken feh aktar men missing cell.
total_null = int(summary["LiteralNULL"].sum())
total_na = int(summary["LiteralNA"].sum())
total_flagged = int(summary["TotalFlagged"].sum())

print("\n" + "-" * 65)
print("SUMMARY")
print("-" * 65)

print("Empty cells:", total_empty)
print("Literal NULL cells:", total_null)
print("Literal NA cells:", total_na)
print("Total flagged cells:", total_flagged)

# ----------------------------------------------------------
# 6. Verify the observed dataset counts
# ----------------------------------------------------------

# Expected counts checks le dataset de; law el source et8ayar el assert momken yefshal.
expected_counts = {
    "Company": (0, 75641, 0),
    "Agent": (0, 8131, 0),
    "Country": (0, 24, 0),
    "Children": (0, 0, 4),
}

indexed = summary.set_index("Feature")  # Bne5aly Feature index 3ashan negeeb el counts bel column name.

for feature, expected in expected_counts.items():

    actual = (
        int(indexed.loc[feature, "EmptyCells"]),
        int(indexed.loc[feature, "LiteralNULL"]),
        int(indexed.loc[feature, "LiteralNA"])
    )

    # Bn2aren el observed counts bel expected counts, law fe far2 el script ye2af.
    assert actual == expected, (
        f"{feature}: expected {expected}, got {actual}"
    )

assert total_empty == 0
assert total_null == 83796
assert total_na == 4
assert total_flagged == 83800

assert set(affected["Feature"]) == set(
    expected_counts
)

print("\nAll expected missing-value markers: VERIFIED")

# ----------------------------------------------------------
# 7. Compare with normal pandas missing-value handling
# ----------------------------------------------------------

df_default = pd.read_csv(dataset_path)  # Bn2ra el CSV bel default parsing w n2aren: Pandas 3araf 28 missing bas hena.

pandas_missing = df_default.isna().sum()

print("\nMissing values under default pandas parsing:")

for feature in expected_counts:
    print(
        f"{feature}: {int(pandas_missing[feature])}"
    )

assert int(pandas_missing.sum()) == 28

print("\nPandas missing-value count: VERIFIED")
print(
    "Explanation: Agent and Company contain leading spaces "
    "before NULL, so pandas does not automatically classify "
    "those entries as missing."
)

# ----------------------------------------------------------
# 8. Confirm the relevant selected model features
# ----------------------------------------------------------

# Bnerage3 el feature lists el script by2raha w net2aked en Agent w Company excluded.
for task in (
    "regression",
    "classification",
    "clustering"
):

    features_file = (
        project_folder
        / "outputs"
        / f"{task}_features.txt"
    )

    # Bn2ra kol feature name men el text file w nsheel el empty lines.
    features = [
        line.strip()
        for line in features_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert "Agent" not in features
    assert "Company" not in features

    print(
        f"{task.title()}: "
        "Agent and Company excluded."
    )

# ----------------------------------------------------------
# 9. Save corrected audit
# ----------------------------------------------------------

summary_path = (
    output_folder
    / "missing_value_semantic_audit.csv"
)

# Bn7faz audit CSV lel report w lel visualization script; H2.csv mesh byet8ayar.
summary.to_csv(
    summary_path,
    index=False
)

print("\nCorrected audit saved:")
print(summary_path)

# ----------------------------------------------------------
# 10. Final status
# ----------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 5.4 - MISSING VALUE AUDIT COMPLETE")
print("=" * 65)

print("Total flagged cells:", total_flagged)
print("Original H2.csv modified: NO")
print("Pipelines modified: NO")
print("Models retrained: NO")
print("Model metrics changed: NO")
print("Test predictions generated: NO")

print(
    "\nNOTE: The meaning of NULL in Agent and "
    "Company is a documented possibility, "
    "not a proven interpretation."
)
