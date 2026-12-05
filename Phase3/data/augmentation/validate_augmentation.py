
import re
import json
import html
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
AUG = DATA / "augmentation"
RESULTS = ROOT / "results" / "augmentation"

RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN = DATA / "train.csv"
TEST = DATA / "test.csv"

SOURCE = (
    AUG / "synthetic" / "synthetic_sarcastic_194_revised.csv"
)

THRESHOLD = 0.85

# ============================================================
# Helpers
# ============================================================

def normalize(text):

    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# Load datasets
# ============================================================

train = pd.read_csv(
    TRAIN,
    dtype=str,
    keep_default_na=False
)

test = pd.read_csv(
    TEST,
    dtype=str,
    keep_default_na=False
)

aug = pd.read_csv(
    SOURCE,
    dtype=str,
    keep_default_na=False
)

required = [
    "id",
    "parent_comment",
    "reply",
    "ground_truth"
]

for column in required:

    if column not in aug.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

print("=" * 70)
print("SARCASMLENS AUGMENTATION VALIDATION")
print("=" * 70)

print("Original training samples:", len(train))
print("Original testing samples:", len(test))
print("Generated samples:", len(aug))

# ============================================================
# Structural validation
# ============================================================

missing_values = {
    col: int(
        aug[col].str.strip().eq("").sum()
    )
    for col in required
}

duplicate_ids = int(
    aug["id"].duplicated().sum()
)

aug_replies = aug["reply"].map(normalize)

aug_parents = aug["parent_comment"].map(normalize)

duplicate_replies = int(
    aug_replies.duplicated().sum()
)

invalid_labels = int(
    (~aug["ground_truth"].eq("sarcastic")).sum()
)

original = pd.concat(
    [train, test],
    ignore_index=True
)

original_replies = set(
    original["reply"].map(normalize)
)

original_ids = set(original["id"])

test_parents = set(
    test["parent_comment"].map(normalize)
)

reply_overlap = aug_replies.isin(
    original_replies
)

parent_overlap = aug_parents.isin(
    test_parents
)

id_overlap = aug["id"].isin(
    original_ids
)

# ============================================================
# Near-duplicate screening
# ============================================================

# Fit on augmentation replies only.
# Original data is transformed for overlap screening.

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    sublinear_tf=True
)

X_aug = vectorizer.fit_transform(
    aug_replies
)

X_original = vectorizer.transform(
    original["reply"].map(normalize)
)

similarity_original = cosine_similarity(
    X_aug,
    X_original
)

similarity_internal = cosine_similarity(
    X_aug,
    X_aug
)

near_original = []
near_internal = []

flagged_ids = set()

# ============================================================
# Similarity to original dataset
# ============================================================

for i in range(len(aug)):

    for j in range(len(original)):

        score = float(
            similarity_original[i, j]
        )

        if score >= THRESHOLD:

            flagged_ids.add(
                aug.iloc[i]["id"]
            )

            near_original.append({

                "augmentation_id":
                    aug.iloc[i]["id"],

                "original_id":
                    original.iloc[j]["id"],

                "original_split":
                    "train" if j < len(train)
                    else "test",

                "similarity": score,

                "augmentation_reply":
                    aug.iloc[i]["reply"],

                "original_reply":
                    original.iloc[j]["reply"]
            })

# ============================================================
# Similarity within augmentation dataset
# ============================================================

for i in range(len(aug)):

    for j in range(i + 1, len(aug)):

        score = float(
            similarity_internal[i, j]
        )

        if score >= THRESHOLD:

            flagged_ids.add(
                aug.iloc[i]["id"]
            )

            flagged_ids.add(
                aug.iloc[j]["id"]
            )

            near_internal.append({

                "id_1": aug.iloc[i]["id"],
                "id_2": aug.iloc[j]["id"],
                "similarity": score,
                "reply_1": aug.iloc[i]["reply"],
                "reply_2": aug.iloc[j]["reply"]
            })

# ============================================================
# Save similarity reports
# ============================================================

pd.DataFrame(
    near_original,
    columns=[
        "augmentation_id",
        "original_id",
        "original_split",
        "similarity",
        "augmentation_reply",
        "original_reply"
    ]
).to_csv(
    RESULTS / "near_duplicates_original.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    near_internal,
    columns=[
        "id_1",
        "id_2",
        "similarity",
        "reply_1",
        "reply_2"
    ]
).to_csv(
    RESULTS / "near_duplicates_internal.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# Human verification queue
# ============================================================

review = aug.copy()

review["exact_reply_overlap"] = (
    reply_overlap
)

review["test_parent_overlap"] = (
    parent_overlap
)

review["original_id_overlap"] = (
    id_overlap
)

review["near_duplicate_flag"] = (
    review["id"].isin(flagged_ids)
)

review["data_origin"] = "AI-generated synthetic"

review["turkish_parent_verified"] = ""
review["same_sentence_verified"] = ""
review["sarcasm_verified"] = ""
review["natural_language_verified"] = ""
review["fan_domain_verified"] = ""

review["review_status"] = "pending"
review["review_notes"] = ""

review_path = (
    AUG / "synthetic"
    / "sarcastic_revised_verification_queue.csv"
)

if not review_path.exists():

    review.to_csv(
        review_path,
        index=False,
        encoding="utf-8-sig"
    )

else:

    print("Existing verification queue preserved.")

# ============================================================
# Summary
# ============================================================

summary = {

    "original_train_samples": len(train),

    "original_test_samples": len(test),

    "augmentation_samples": len(aug),

    "unique_parent_comments":
        int(aug_parents.nunique()),

    "missing_required_values":
        missing_values,

    "duplicate_ids":
        duplicate_ids,

    "duplicate_normalized_replies":
        duplicate_replies,

    "invalid_labels":
        invalid_labels,

    "original_id_overlap":
        int(id_overlap.sum()),

    "exact_reply_overlap":
        int(reply_overlap.sum()),

    "original_test_parent_overlap":
        int(parent_overlap.sum()),

    "near_duplicate_threshold":
        THRESHOLD,

    "near_duplicate_original_pairs":
        len(near_original),

    "near_duplicate_internal_pairs":
        len(near_internal),

    "samples_flagged_for_similarity":
        len(flagged_ids),

    "data_origin":
        "AI-generated synthetic",

    "human_verification_required":
        True,

    "original_dataset_modified":
        False
}

summary["structural_validation_passed"] = (

    len(aug) == 194

    and sum(missing_values.values()) == 0

    and duplicate_ids == 0

    and duplicate_replies == 0

    and invalid_labels == 0

    and int(id_overlap.sum()) == 0

    and int(reply_overlap.sum()) == 0

    and int(parent_overlap.sum()) == 0
)

with open(
    RESULTS / "augmentation_validation.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nVerification queue:", review_path)

print("Original train/test files remain unchanged.")

print("Human verification is required before merging.")
