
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
SYNTHETIC = DATA / "augmentation" / "synthetic"
RESULTS = ROOT / "results" / "augmentation"

RESULTS.mkdir(parents=True, exist_ok=True)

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


def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


# ============================================================
# Load datasets
# ============================================================

train = load_csv(DATA / "train.csv")

test = load_csv(DATA / "test.csv")

sarcastic = load_csv(
    SYNTHETIC / "synthetic_sarcastic_194_revised.csv"
)

ambiguous = load_csv(
    SYNTHETIC / "synthetic_ambiguous_94_revised.csv"
)

required = [
    "id",
    "parent_comment",
    "reply",
    "ground_truth"
]

for column in required:
    if column not in ambiguous.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

print("=" * 70)
print("AMBIGUOUS AUGMENTATION VALIDATION")
print("=" * 70)

print("Original training:", len(train))
print("Original testing:", len(test))
print("Synthetic sarcastic:", len(sarcastic))
print("Synthetic ambiguous:", len(ambiguous))

# ============================================================
# Reference datasets
# ============================================================

train_ref = train.assign(reference_split="train")

test_ref = test.assign(reference_split="test")

sarcastic_ref = sarcastic.assign(
    reference_split="synthetic_sarcastic"
)

reference = pd.concat(
    [train_ref, test_ref, sarcastic_ref],
    ignore_index=True
)

# ============================================================
# Structural validation
# ============================================================

missing_values = {
    col: int(
        ambiguous[col].str.strip().eq("").sum()
    )
    for col in required
}

amb_replies = ambiguous["reply"].map(normalize)

amb_parents = ambiguous["parent_comment"].map(
    normalize
)

ref_replies = reference["reply"].map(normalize)

duplicate_ids = int(
    ambiguous["id"].duplicated().sum()
)

duplicate_replies = int(
    amb_replies.duplicated().sum()
)

duplicate_parents = int(
    amb_parents.duplicated().sum()
)

invalid_labels = int(
    (~ambiguous["ground_truth"].eq("ambiguous")).sum()
)

id_overlap = ambiguous["id"].isin(
    set(reference["id"])
)

reply_overlap = amb_replies.isin(
    set(ref_replies)
)

test_parent_overlap = amb_parents.isin(
    set(test["parent_comment"].map(normalize))
)

sarcastic_parent_overlap = amb_parents.isin(
    set(sarcastic["parent_comment"].map(normalize))
)

# ============================================================
# Near-duplicate screening
# ============================================================

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    sublinear_tf=True
)

X_amb = vectorizer.fit_transform(
    amb_replies
)

X_ref = vectorizer.transform(
    ref_replies
)

similarity_reference = cosine_similarity(
    X_amb,
    X_ref
)

similarity_internal = cosine_similarity(
    X_amb,
    X_amb
)

near_reference = []
near_internal = []

flagged_ids = set()

# ============================================================
# Compare with reference datasets
# ============================================================

for i in range(len(ambiguous)):

    for j in range(len(reference)):

        score = float(
            similarity_reference[i, j]
        )

        if score >= THRESHOLD:

            flagged_ids.add(
                ambiguous.iloc[i]["id"]
            )

            near_reference.append({
                "ambiguous_id":
                    ambiguous.iloc[i]["id"],

                "reference_id":
                    reference.iloc[j]["id"],

                "reference_split":
                    reference.iloc[j]["reference_split"],

                "similarity": score,

                "ambiguous_reply":
                    ambiguous.iloc[i]["reply"],

                "reference_reply":
                    reference.iloc[j]["reply"]
            })

# ============================================================
# Internal similarity
# ============================================================

for i in range(len(ambiguous)):

    for j in range(i + 1, len(ambiguous)):

        score = float(
            similarity_internal[i, j]
        )

        if score >= THRESHOLD:

            flagged_ids.add(
                ambiguous.iloc[i]["id"]
            )

            flagged_ids.add(
                ambiguous.iloc[j]["id"]
            )

            near_internal.append({
                "id_1": ambiguous.iloc[i]["id"],
                "id_2": ambiguous.iloc[j]["id"],
                "similarity": score,
                "reply_1": ambiguous.iloc[i]["reply"],
                "reply_2": ambiguous.iloc[j]["reply"]
            })

# ============================================================
# Save similarity reports
# ============================================================

pd.DataFrame(
    near_reference,
    columns=[
        "ambiguous_id",
        "reference_id",
        "reference_split",
        "similarity",
        "ambiguous_reply",
        "reference_reply"
    ]
).to_csv(
    RESULTS / "revised_ambiguous_near_duplicates_reference.csv",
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
    RESULTS / "revised_ambiguous_near_duplicates_internal.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# Verification queue
# ============================================================

review = ambiguous.copy()

review["exact_reply_overlap"] = reply_overlap

review["original_id_overlap"] = id_overlap

review["test_parent_overlap"] = test_parent_overlap

review["sarcastic_parent_overlap"] = (
    sarcastic_parent_overlap
)

review["near_duplicate_flag"] = (
    review["id"].isin(flagged_ids)
)

review["data_origin"] = "AI-generated synthetic"

review["turkish_parent_verified"] = ""
review["same_sentence_verified"] = ""
review["ambiguity_verified"] = ""
review["natural_language_verified"] = ""
review["fan_domain_verified"] = ""

review["sincere_interpretation"] = ""
review["sarcastic_interpretation"] = ""

review["review_status"] = "pending"
review["review_notes"] = ""

review_path = (
    SYNTHETIC / "ambiguous_revised_verification_queue.csv"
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
# Validation summary
# ============================================================

summary = {
    "original_train_samples": len(train),

    "original_test_samples": len(test),

    "synthetic_sarcastic_samples": len(sarcastic),

    "synthetic_ambiguous_samples": len(ambiguous),

    "total_generated_samples":
        len(sarcastic) + len(ambiguous),

    "unique_parent_comments":
        int(amb_parents.nunique()),

    "missing_required_values": missing_values,

    "duplicate_ids": duplicate_ids,

    "duplicate_normalized_replies": duplicate_replies,

    "duplicate_normalized_parents": duplicate_parents,

    "invalid_labels": invalid_labels,

    "reference_id_overlap": int(id_overlap.sum()),

    "reference_reply_overlap": int(reply_overlap.sum()),

    "test_parent_overlap": int(test_parent_overlap.sum()),

    "sarcastic_parent_overlap":
        int(sarcastic_parent_overlap.sum()),

    "near_duplicate_threshold": THRESHOLD,

    "near_duplicate_reference_pairs":
        len(near_reference),

    "near_duplicate_internal_pairs":
        len(near_internal),

    "samples_flagged_for_similarity":
        len(flagged_ids),

    "data_origin": "AI-generated synthetic",

    "human_verification_required": True,

    "original_dataset_modified": False
}

summary["structural_validation_passed"] = (
    len(ambiguous) == 94
    and sum(missing_values.values()) == 0
    and duplicate_ids == 0
    and duplicate_replies == 0
    and duplicate_parents == 0
    and invalid_labels == 0
    and int(id_overlap.sum()) == 0
    and int(reply_overlap.sum()) == 0
    and int(test_parent_overlap.sum()) == 0
    and int(sarcastic_parent_overlap.sum()) == 0
)

summary["similarity_review_required"] = (
    len(flagged_ids) > 0
)

with open(
    RESULTS / "revised_ambiguous_validation.json",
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

