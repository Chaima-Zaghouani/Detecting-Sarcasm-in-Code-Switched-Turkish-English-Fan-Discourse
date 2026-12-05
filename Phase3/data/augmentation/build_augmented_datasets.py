
import json
import hashlib
import html
import re
import unicodedata
from pathlib import Path

import pandas as pd

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
AUG = DATA / "augmentation"
SYNTHETIC = AUG / "synthetic"
PROCESSED = AUG / "processed"
RESULTS = ROOT / "results" / "augmentation"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"

SARC_PATH = (
    SYNTHETIC / "synthetic_sarcastic_194_revised.csv"
)

AMB_PATH = (
    SYNTHETIC / "synthetic_ambiguous_94_revised.csv"
)

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

# Preliminary experiment using proposed synthetic labels.
# Independent human verification is still pending.

EXPERIMENT_STATUS = "preliminary_synthetic_augmentation"

# ============================================================
# Helpers
# ============================================================

def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def normalize(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def distribution(df):
    counts = df["ground_truth"].value_counts()

    return {
        label: int(counts.get(label, 0))
        for label in LABELS
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


# ============================================================
# Preserve original file hashes
# ============================================================

train_hash_before = sha256(TRAIN_PATH)
test_hash_before = sha256(TEST_PATH)

# ============================================================
# Load datasets
# ============================================================

train = load_csv(TRAIN_PATH)
test = load_csv(TEST_PATH)

sarcastic = load_csv(SARC_PATH)
ambiguous = load_csv(AMB_PATH)

original_columns = train.columns.tolist()

required = [
    "id",
    "parent_comment",
    "reply",
    "ground_truth"
]

for name, df in [
    ("original train", train),
    ("synthetic sarcastic", sarcastic),
    ("synthetic ambiguous", ambiguous)
]:

    for col in required:

        require(
            col in df.columns,
            f"{name}: missing column {col}"
        )

        require(
            df[col].str.strip().ne("").all(),
            f"{name}: empty values in {col}"
        )

# ============================================================
# Check expected counts and labels
# ============================================================

require(len(train) == 640, "Expected 640 training rows")
require(len(test) == 160, "Expected 160 testing rows")

require(
    len(sarcastic) == 194,
    "Expected 194 synthetic sarcastic rows"
)

require(
    len(ambiguous) == 94,
    "Expected 94 synthetic ambiguous rows"
)

require(
    sarcastic["ground_truth"].eq("sarcastic").all(),
    "Invalid sarcastic labels"
)

require(
    ambiguous["ground_truth"].eq("ambiguous").all(),
    "Invalid ambiguous labels"
)

require(
    distribution(train) == {
        "non-sarcastic": 528,
        "ambiguous": 106,
        "sarcastic": 6
    },
    "Unexpected original training distribution"
)

# ============================================================
# Combined synthetic validation
# ============================================================

synthetic = pd.concat(
    [sarcastic, ambiguous],
    ignore_index=True
)

original = pd.concat(
    [train, test],
    ignore_index=True
)

require(
    not synthetic["id"].duplicated().any(),
    "Duplicate synthetic IDs"
)

require(
    not synthetic["reply"].map(normalize).duplicated().any(),
    "Duplicate normalized synthetic replies"
)

require(
    not synthetic["id"].isin(original["id"]).any(),
    "Synthetic ID overlaps original data"
)

require(
    not synthetic["reply"].map(normalize).isin(
        original["reply"].map(normalize)
    ).any(),
    "Synthetic reply overlaps original data"
)

require(
    not synthetic["parent_comment"].map(normalize).isin(
        test["parent_comment"].map(normalize)
    ).any(),
    "Synthetic parent overlaps test data"
)

# ============================================================
# Match original dataset schema
# ============================================================

def prepare_synthetic(df):

    result = df.copy()

    # Do not fabricate real platform or timestamp metadata.

    result["platform"] = "Synthetic"
    result["timestamp"] = ""
    result["language_mix"] = "Mixed"

    for col in original_columns:

        if col not in result.columns:
            result[col] = ""

    return result[original_columns].copy()


sarc_prepared = prepare_synthetic(sarcastic)
amb_prepared = prepare_synthetic(ambiguous)

# ============================================================
# Build augmented training datasets
# ============================================================

train_v2 = pd.concat(
    [train, sarc_prepared],
    ignore_index=True
)

train_v3 = pd.concat(
    [train, sarc_prepared, amb_prepared],
    ignore_index=True
)

# ============================================================
# Final dataset checks
# ============================================================

for name, df, expected in [
    ("V2", train_v2, 834),
    ("V3", train_v3, 928)
]:

    require(
        len(df) == expected,
        f"{name}: unexpected sample count"
    )

    require(
        not df["id"].duplicated().any(),
        f"{name}: duplicate IDs"
    )

    require(
        not df["id"].isin(test["id"]).any(),
        f"{name}: test ID overlap"
    )

    require(
        df["ground_truth"].isin(LABELS).all(),
        f"{name}: invalid labels"
    )

    require(
        df.iloc[:len(train)].reset_index(drop=True).equals(
            train.reset_index(drop=True)
        ),
        f"{name}: original training rows changed"
    )

require(
    distribution(train_v2) == {
        "non-sarcastic": 528,
        "ambiguous": 106,
        "sarcastic": 200
    },
    "Unexpected V2 distribution"
)

require(
    distribution(train_v3) == {
        "non-sarcastic": 528,
        "ambiguous": 200,
        "sarcastic": 200
    },
    "Unexpected V3 distribution"
)

# ============================================================
# Save augmented datasets
# ============================================================

v2_path = PROCESSED / "train_v2.csv"
v3_path = PROCESSED / "train_v3.csv"

train_v2.to_csv(
    v2_path,
    index=False,
    encoding="utf-8-sig"
)

train_v3.to_csv(
    v3_path,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# Preserve augmentation provenance
# ============================================================

def provenance(df, source_file, version):

    result = pd.DataFrame({
        "id": df["id"],
        "proposed_label": df["ground_truth"],
        "data_origin": "AI-generated synthetic",
        "source_file": source_file,
        "human_verification": "pending",
        "first_dataset_version": version,
        "experiment_status": EXPERIMENT_STATUS
    })

    if "domain" in df.columns:
        result["domain"] = df["domain"]

    if "review_status" in df.columns:
        result["review_status"] = df["review_status"]

    return result


provenance_df = pd.concat(
    [
        provenance(
            sarcastic,
            SARC_PATH.name,
            "V2"
        ),

        provenance(
            ambiguous,
            AMB_PATH.name,
            "V3"
        )
    ],
    ignore_index=True
)

provenance_df.to_csv(
    PROCESSED / "augmentation_provenance.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# Verify original files remain unchanged
# ============================================================

require(
    sha256(TRAIN_PATH) == train_hash_before,
    "Original training file changed"
)

require(
    sha256(TEST_PATH) == test_hash_before,
    "Original testing file changed"
)

# ============================================================
# Save dataset statistics
# ============================================================

comparison = []

for version, df, synthetic_count in [
    ("V1", train, 0),
    ("V2", train_v2, 194),
    ("V3", train_v3, 288)
]:

    counts = distribution(df)

    comparison.append({
        "dataset_version": version,
        "non_sarcastic": counts["non-sarcastic"],
        "ambiguous": counts["ambiguous"],
        "sarcastic": counts["sarcastic"],
        "original_samples": len(train),
        "synthetic_samples": synthetic_count,
        "total_training_samples": len(df),
        "test_samples": len(test),
        "synthetic_percentage": round(
            100 * synthetic_count / len(df),
            4
        )
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    RESULTS / "augmented_dataset_comparison.csv",
    index=False
)

# ============================================================
# Save reproducibility metadata
# ============================================================

summary = {
    "experiment_status": EXPERIMENT_STATUS,

    "original_train_samples": len(train),

    "original_test_samples": len(test),

    "synthetic_sarcastic_samples": len(sarcastic),

    "synthetic_ambiguous_samples": len(ambiguous),

    "total_synthetic_samples": len(synthetic),

    "v1_distribution": distribution(train),

    "v2_distribution": distribution(train_v2),

    "v3_distribution": distribution(train_v3),

    "v1_training_samples": len(train),

    "v2_training_samples": len(train_v2),

    "v3_training_samples": len(train_v3),

    "synthetic_provenance_preserved": True,

    "human_verification_completed": False,

    "original_train_modified": False,

    "original_test_modified": False,

    "original_train_sha256": train_hash_before,

    "original_test_sha256": test_hash_before,

    "synthetic_sarcastic_sha256": sha256(SARC_PATH),

    "synthetic_ambiguous_sha256": sha256(AMB_PATH),

    "train_v2_sha256": sha256(v2_path),

    "train_v3_sha256": sha256(v3_path),

    "allowed_model_features": [
        "parent_comment",
        "reply"
    ],

    "validation_policy":
        "Real-only grouped validation folds; "
        "synthetic samples restricted to training folds",

    "limitations": [
        "Synthetic labels are proposed, not human-verified",
        "Synthetic language may contain generation artifacts",
        "Original test set has been examined previously",
        "Independent real-world evaluation is recommended"
    ]
}

with open(
    RESULTS / "augmented_dataset_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

# ============================================================
# Print results
# ============================================================

print("=" * 80)
print("SARCASMLENS AUGMENTED DATASETS")
print("=" * 80)

print("\nDATASET COMPARISON\n")

print(
    comparison_df.to_string(index=False)
)

print("\nGenerated datasets:")

print(v2_path)
print(v3_path)

print(
    PROCESSED / "augmentation_provenance.csv"
)

print("\nOriginal training file unchanged: True")
print("Original testing file unchanged: True")

print("Synthetic provenance preserved: True")
print("Human verification completed: False")

print("\nExperiment status:", EXPERIMENT_STATUS)

print("\nDATASET BUILD COMPLETED SUCCESSFULLY")
