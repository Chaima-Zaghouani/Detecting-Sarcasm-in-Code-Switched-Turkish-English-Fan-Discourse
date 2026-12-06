
from pathlib import Path
import pandas as pd
import unicodedata
import html
import re
import json

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
V4 = DATA / "augmentation" / "v4"

V3_FILE = DATA / "augmentation" / "processed" / "train_v3.csv"
TRAIN_FILE = DATA / "train.csv"
TEST_FILE = DATA / "test.csv"

CANDIDATES = V4 / "candidates"
OUTPUT = V4 / "processed"
RESULTS = ROOT / "results" / "augmentation_v4"

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

LABELS = ["non-sarcastic", "ambiguous", "sarcastic"]

# ============================================================
# Normalization
# ============================================================

def normalize(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


# ============================================================
# Load existing datasets
# ============================================================

original = load_csv(TRAIN_FILE)
v3 = load_csv(V3_FILE)
test = load_csv(TEST_FILE)

label_col = next(
    (
        c for c in ["ground_truth", "label"]
        if c in original.columns
    ),
    None
)

if label_col is None:
    raise ValueError("Training label column not found.")

if label_col not in v3.columns:
    raise ValueError("V3 label column does not match original.")

required = ["id", "parent_comment", "reply"]

for name, df in [
    ("Original train", original),
    ("V3", v3),
    ("Test", test)
]:
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

if not set(v3[label_col]).issubset(LABELS):
    raise ValueError("Unexpected labels in V3.")

if v3["id"].duplicated().any():
    raise ValueError("Duplicate IDs in V3.")

print("\nOriginal training distribution:")
print(original[label_col].value_counts())

print("\nV3 training distribution:")
print(v3[label_col].value_counts())

# ============================================================
# Load all adaptation batches
# ============================================================

files = sorted(
    CANDIDATES.glob(
        "sarc_bilingual_adaptation_batch_*.csv"
    )
)

if not files:
    raise FileNotFoundError("No adaptation batches found.")

batches = pd.concat(
    [load_csv(f) for f in files],
    ignore_index=True
)

if batches["id"].duplicated().any():
    raise ValueError("Duplicate candidate IDs.")

print("\nTotal source candidates:", len(batches))

print("\nReview status:")
print(batches["review_status"].value_counts())

# ============================================================
# Select higher-confidence candidates only
# ============================================================

selected = batches[
    (
        batches["review_status"]
        == "ai_adapted_pending_human_review"
    )
    &
    (
        batches["proposed_label"]
        .str.strip().str.lower()
        == "sarcastic"
    )
    &
    (
        batches["adapted_parent_comment"]
        .str.strip() != ""
    )
    &
    (
        batches["adapted_reply"]
        .str.strip() != ""
    )
].copy()

print("\nEligible V4 candidates:", len(selected))

# ============================================================
# Duplicate and leakage protection
# ============================================================

test_parents = set(
    test["parent_comment"].map(normalize)
)

test_replies = set(
    test["reply"].map(normalize)
)

test_ids = set(test["id"])

existing_parents = set(
    v3["parent_comment"].map(normalize)
)

existing_replies = set(
    v3["reply"].map(normalize)
)

existing_ids = set(v3["id"])

accepted = []
provenance = []
rejected = []

for _, row in selected.iterrows():

    parent = row["adapted_parent_comment"].strip()
    reply = row["adapted_reply"].strip()

    p = normalize(parent)
    r = normalize(reply)

    sample_id = row["id"]

    reason = None

    if sample_id in test_ids:
        reason = "test_id_overlap"

    elif p in test_parents:
        reason = "test_parent_overlap"

    elif r in test_replies:
        reason = "test_reply_overlap"

    elif sample_id in existing_ids:
        reason = "duplicate_id"

    elif p in existing_parents:
        reason = "duplicate_parent"

    elif r in existing_replies:
        reason = "duplicate_reply"

    elif len(reply.split()) < 3:
        reason = "reply_too_short"

    if reason:
        rejected.append({
            "id": sample_id,
            "reason": reason
        })
        continue

    # Preserve the original training schema
    new_row = {c: "" for c in v3.columns}

    new_row["id"] = sample_id
    new_row["parent_comment"] = parent
    new_row["reply"] = reply
    new_row[label_col] = "sarcastic"

    if "platform" in new_row:
        new_row["platform"] = "Synthetic"

    if "language_mix" in new_row:
        new_row["language_mix"] = "Mixed"

    accepted.append(new_row)

    provenance.append({
        "id": sample_id,
        "source_id": row.get("source_id", ""),
        "source_dataset": row.get("source_dataset", ""),
        "source_subreddit": row.get("source_subreddit", ""),
        "label": "sarcastic",
        "provenance": "ai_source_based_bilingual_adaptation",
        "human_verified": False,
        "review_status": row["review_status"],
        "source_permissions_verified": False
    })

    existing_ids.add(sample_id)
    existing_parents.add(p)
    existing_replies.add(r)

# ============================================================
# Build V4
# ============================================================

new_data = pd.DataFrame(
    accepted,
    columns=v3.columns
)

v4 = pd.concat(
    [v3, new_data],
    ignore_index=True
)

v4 = v4.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

assert v4["id"].is_unique
assert not set(v4["id"]) & test_ids
assert set(v4[label_col]) == set(LABELS)

# ============================================================
# Save outputs
# ============================================================

v4.to_csv(
    OUTPUT / "train_v4.csv",
    index=False,
    encoding="utf-8-sig"
)

new_data.to_csv(
    OUTPUT / "accepted_v4_adaptations.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    provenance,
    columns=[
        "id", "source_id", "source_dataset",
        "source_subreddit", "label", "provenance",
        "human_verified", "review_status",
        "source_permissions_verified"
    ]
).to_csv(
    OUTPUT / "v4_adaptation_provenance.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    rejected,
    columns=["id", "reason"]
).to_csv(
    RESULTS / "rejected_candidates.csv",
    index=False
)

# ============================================================
# Dataset summary
# ============================================================

distribution = pd.DataFrame({
    "V1": original[label_col].value_counts(),
    "V3": v3[label_col].value_counts(),
    "V4": v4[label_col].value_counts()
}).reindex(LABELS).fillna(0).astype(int)

distribution.loc["Total"] = distribution.sum()

distribution.to_csv(
    RESULTS / "dataset_comparison.csv"
)

summary = {
    "original_training_samples": len(original),
    "v3_training_samples": len(v3),
    "v4_training_samples": len(v4),
    "source_candidates": len(batches),
    "eligible_candidates": len(selected),
    "accepted_candidates": len(accepted),
    "rejected_candidates": len(rejected),
    "class_distribution": {
        label: int((v4[label_col] == label).sum())
        for label in LABELS
    },
    "test_samples": len(test),
    "test_modified": False,
    "new_adaptation_exact_overlap_checks": "passed",
    "human_verification_completed": False,
    "source_permissions_verified": False,
    "experiment_status": "preliminary_ai_assisted_augmentation"
}

with open(
    RESULTS / "dataset_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("V4 DATASET COMPARISON")
print("=" * 60)

print(distribution)

print("\nAccepted adaptations:", len(accepted))
print("Rejected adaptations:", len(rejected))
print("Test samples:", len(test))
print("Test modified: False")

print("\nSaved dataset:")
print(OUTPUT / "train_v4.csv")

print("\nV4 DATASET BUILD COMPLETED")
