
"""
SarcasmLens - Phase 3
Dataset Audit and Visualization

Project:
Detecting Sarcasm in Code-Switched
Turkish-English Fan Discourse
"""

from pathlib import Path
import json
import re
import unicodedata

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FIGURE STYLE
# ============================================================

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TRAIN_COLOR = "#27866B"
TEST_COLOR = "#4676C4"

CLASS_COLORS = [
    "#4676C4",
    "#E6A23C",
    "#D9534F",
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def save_json(data, filename):
    path = RESULTS_DIR / filename

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print(f"Saved: {path.name}")


def save_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved figure: {filename}")


def normalize_text(value):
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKC", str(value))
    value = value.casefold()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalized_values(series):
    values = set(series.map(normalize_text))
    values.discard("")
    return values


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 4. LOAD DATASETS
# ============================================================

print_section("LOADING DATASETS")

train = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={"id": str},
)

test = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype={"id": str},
)

solution = pd.read_csv(
    DATA_DIR / "solution.csv",
    dtype={"id": str},
)

sample = pd.read_csv(
    DATA_DIR / "sample_submission.csv",
    dtype={"id": str},
)

datasets = {
    "train": train,
    "test": test,
    "solution": solution,
    "sample_submission": sample,
}

for name, df in datasets.items():
    print(f"{name}: {df.shape}")


# ============================================================
# 5. VALIDATE DATASET SCHEMAS
# ============================================================

print_section("SCHEMA VALIDATION")

expected_columns = {
    "train": {
        "id",
        "platform",
        "parent_comment",
        "reply",
        "language_mix",
        "ground_truth",
    },
    "test": {
        "id",
        "platform",
        "parent_comment",
        "reply",
        "language_mix",
    },
    "solution": {
        "id",
        "ground_truth",
        "Usage",
    },
    "sample_submission": {
        "id",
        "ground_truth",
    },
}

for name, df in datasets.items():

    missing = expected_columns[name] - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if df["id"].isna().any():
        raise ValueError(
            f"{name}: missing IDs detected"
        )

    if df["id"].duplicated().any():
        raise ValueError(
            f"{name}: duplicate IDs detected"
        )

    print(f"[PASS] {name}")


# ============================================================
# 6. VALIDATE TEST AND SOLUTION ALIGNMENT
# ============================================================

print_section("TEST-SOLUTION ALIGNMENT")

test_ids = set(test["id"])
solution_ids = set(solution["id"])
sample_ids = set(sample["id"])

if test_ids != solution_ids:
    raise ValueError(
        "Test and solution IDs do not match"
    )

if test_ids != sample_ids:
    raise ValueError(
        "Test and sample submission IDs do not match"
    )

if train["ground_truth"].isna().any():
    raise ValueError("Missing training labels")

if solution["ground_truth"].isna().any():
    raise ValueError("Missing test labels")

print("[PASS] Test and solution IDs match")
print("[PASS] Test and sample submission IDs match")

test_labeled = test.merge(
    solution,
    on="id",
    how="left",
    validate="one_to_one",
)

print(f"Labeled test shape: {test_labeled.shape}")


# ============================================================
# 7. DATASET SUMMARY
# ============================================================

print_section("DATASET SUMMARY")

total = len(train) + len(test)

summary = {
    "project": "SarcasmLens",
    "total_samples": int(total),
    "training_samples": int(len(train)),
    "testing_samples": int(len(test)),
    "training_percentage": round(
        len(train) / total * 100, 2
    ),
    "testing_percentage": round(
        len(test) / total * 100, 2
    ),
    "target_column": "ground_truth",
    "input_features": [
        "platform",
        "parent_comment",
        "reply",
        "language_mix",
    ],
    "training_classes": sorted(
        train["ground_truth"].astype(str).unique().tolist()
    ),
}

print(json.dumps(summary, indent=4))

save_json(summary, "dataset_summary.json")


# ============================================================
# 8. CLASS DISTRIBUTION
# ============================================================

print_section("CLASS DISTRIBUTION")

classes = (
    train["ground_truth"]
    .value_counts()
    .index.tolist()
)

unseen_test_labels = (
    set(test_labeled["ground_truth"]) - set(classes)
)

if unseen_test_labels:
    raise ValueError(
        f"Unseen test labels: {unseen_test_labels}"
    )

class_rows = []

for split, df in [
    ("Train", train),
    ("Test", test_labeled),
]:

    counts = df["ground_truth"].value_counts()

    for label in classes:

        count = int(counts.get(label, 0))

        class_rows.append({
            "split": split,
            "class": label,
            "count": count,
            "percentage": round(
                count / len(df) * 100, 2
            ),
        })

class_distribution = pd.DataFrame(class_rows)

print(class_distribution.to_string(index=False))

class_distribution.to_csv(
    RESULTS_DIR / "class_distribution.csv",
    index=False,
)

train_counts = train["ground_truth"].value_counts()

imbalance_ratio = (
    train_counts.max() / train_counts.min()
)

print(
    f"\nTraining imbalance ratio: "
    f"{imbalance_ratio:.2f}:1"
)

save_json({
    "majority_class": str(train_counts.idxmax()),
    "majority_count": int(train_counts.max()),
    "minority_class": str(train_counts.idxmin()),
    "minority_count": int(train_counts.min()),
    "imbalance_ratio": float(imbalance_ratio),
}, "class_imbalance.json")


# ============================================================
# 9. CLASS DISTRIBUTION FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=class_distribution,
    x="class",
    y="count",
    hue="split",
    order=classes,
    hue_order=["Train", "Test"],
    palette=[TRAIN_COLOR, TEST_COLOR],
    ax=ax,
)

for container in ax.containers:
    ax.bar_label(container, padding=4, fontsize=10)

ax.set_title("Class Distribution by Dataset Split")
ax.set_xlabel("Sarcasm class")
ax.set_ylabel("Number of samples")
ax.legend(title="Dataset")
ax.margins(y=0.15)

save_figure(fig, "class_distribution.png")


# ============================================================
# 10. CLASS PERCENTAGE FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=class_distribution,
    x="class",
    y="percentage",
    hue="split",
    order=classes,
    hue_order=["Train", "Test"],
    palette=[TRAIN_COLOR, TEST_COLOR],
    ax=ax,
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=4,
        fontsize=10,
    )

ax.set_title("Relative Class Distribution")
ax.set_xlabel("Sarcasm class")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 100)
ax.legend(title="Dataset")

save_figure(fig, "class_percentage.png")


# ============================================================
# 11. MISSING VALUES
# ============================================================

print_section("MISSING VALUES")

missing_rows = []

for name, df in datasets.items():

    for column in df.columns:

        null_count = int(df[column].isna().sum())

        blank_count = int(
            df[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        ) - null_count

        missing_rows.append({
            "dataset": name,
            "column": column,
            "missing_values": null_count,
            "blank_values": blank_count,
            "missing_percentage": round(
                null_count / len(df) * 100, 2
            ),
        })

missing_df = pd.DataFrame(missing_rows)

missing_df.to_csv(
    RESULTS_DIR / "missing_values.csv",
    index=False,
)

print(missing_df.to_string(index=False))


# ============================================================
# 12. DUPLICATES AND LEAKAGE CHECKS
# ============================================================

print_section("DATA INTEGRITY AND LEAKAGE")

train_parents = normalized_values(
    train["parent_comment"]
)

test_parents = normalized_values(
    test["parent_comment"]
)

train_replies = normalized_values(train["reply"])
test_replies = normalized_values(test["reply"])

shared_parents = train_parents & test_parents
shared_replies = train_replies & test_replies

shared_ids = set(train["id"]) & set(test["id"])

train_pairs = set(zip(
    train["parent_comment"].map(normalize_text),
    train["reply"].map(normalize_text),
))

test_pairs = set(zip(
    test["parent_comment"].map(normalize_text),
    test["reply"].map(normalize_text),
))

shared_pairs = train_pairs & test_pairs

integrity = {
    "duplicate_train_rows": int(
        train.duplicated().sum()
    ),
    "duplicate_test_rows": int(
        test.duplicated().sum()
    ),
    "duplicate_train_ids": int(
        train["id"].duplicated().sum()
    ),
    "duplicate_test_ids": int(
        test["id"].duplicated().sum()
    ),
    "shared_train_test_ids": len(shared_ids),
    "shared_normalized_parent_comments": len(
        shared_parents
    ),
    "shared_normalized_replies": len(
        shared_replies
    ),
    "shared_parent_reply_pairs": len(
        shared_pairs
    ),
    "test_solution_ids_match": (
        test_ids == solution_ids
    ),
    "test_sample_ids_match": (
        test_ids == sample_ids
    ),
}

print(json.dumps(integrity, indent=4))

save_json(integrity, "data_integrity.json")

if shared_ids or shared_pairs:
    print(
        "\n[WARNING] Potential sample leakage detected."
    )

if shared_parents:
    print(
        "\n[WARNING] Shared parent comments detected."
    )
    print(
        "Use grouped cross-validation during training."
    )


# ============================================================
# 13. PLATFORM DISTRIBUTION
# ============================================================

print_section("PLATFORM DISTRIBUTION")

combined = pd.concat([
    train.assign(split="Train"),
    test.assign(split="Test"),
], ignore_index=True)

platform_distribution = (
    combined
    .groupby(["split", "platform"], dropna=False)
    .size()
    .reset_index(name="count")
)

print(platform_distribution.to_string(index=False))

platform_distribution.to_csv(
    RESULTS_DIR / "platform_distribution.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=platform_distribution,
    x="platform",
    y="count",
    hue="split",
    hue_order=["Train", "Test"],
    palette=[TRAIN_COLOR, TEST_COLOR],
    ax=ax,
)

for container in ax.containers:
    ax.bar_label(container, padding=4)

ax.set_title("Social Media Platform Distribution")
ax.set_xlabel("Platform")
ax.set_ylabel("Number of samples")
ax.margins(y=0.15)

save_figure(fig, "platform_distribution.png")


# ============================================================
# 14. LANGUAGE MIX DISTRIBUTION
# ============================================================

print_section("LANGUAGE MIX DISTRIBUTION")

language_distribution = (
    combined
    .groupby(["split", "language_mix"], dropna=False)
    .size()
    .reset_index(name="count")
)

print(language_distribution.to_string(index=False))

language_distribution.to_csv(
    RESULTS_DIR / "language_distribution.csv",
    index=False,
)


# ============================================================
# 15. TEXT LENGTH ANALYSIS
# ============================================================

print_section("TEXT LENGTH ANALYSIS")

for column in ["parent_comment", "reply"]:

    combined[f"{column}_words"] = (
        combined[column]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    combined[f"{column}_characters"] = (
        combined[column]
        .fillna("")
        .astype(str)
        .str.len()
    )

length_columns = [
    "parent_comment_words",
    "reply_words",
    "parent_comment_characters",
    "reply_characters",
]

length_summary = (
    combined
    .groupby("split")[length_columns]
    .agg(["mean", "median", "std", "min", "max"])
    .round(2)
)

print(length_summary.to_string())

length_summary.to_csv(
    RESULTS_DIR / "text_length_summary.csv"
)

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

for ax, column, title in [
    (
        axes[0],
        "parent_comment_words",
        "Parent Comment Length",
    ),
    (
        axes[1],
        "reply_words",
        "Reply Length",
    ),
]:

    sns.histplot(
        data=combined,
        x=column,
        hue="split",
        hue_order=["Train", "Test"],
        palette=[TRAIN_COLOR, TEST_COLOR],
        bins=30,
        stat="percent",
        common_norm=False,
        element="step",
        alpha=0.35,
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel("Number of words")
    ax.set_ylabel("Percentage (%)")

save_figure(fig, "text_length_distribution.png")


# ============================================================
# 16. KAGGLE PUBLIC / PRIVATE SPLIT
# ============================================================

print_section("KAGGLE PUBLIC / PRIVATE SPLIT")

split_distribution = (
    test_labeled
    .groupby(
        ["Usage", "ground_truth"],
        dropna=False,
    )
    .size()
    .reset_index(name="count")
)

split_distribution["percentage"] = (
    split_distribution["count"]
    / split_distribution
      .groupby("Usage", dropna=False)["count"]
      .transform("sum")
    * 100
).round(2)

print(split_distribution.to_string(index=False))

split_distribution.to_csv(
    RESULTS_DIR / "split_distribution.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=split_distribution,
    x="ground_truth",
    y="count",
    hue="Usage",
    order=classes,
    ax=ax,
)

for container in ax.containers:
    ax.bar_label(container, padding=4)

ax.set_title("Kaggle Test Split Class Distribution")
ax.set_xlabel("Sarcasm class")
ax.set_ylabel("Number of samples")
ax.legend(title="Kaggle split")
ax.margins(y=0.15)

save_figure(fig, "kaggle_split_distribution.png")


# ============================================================
# 17. FINAL REPORT
# ============================================================

print_section("DATASET AUDIT COMPLETED")

print(f"Total samples: {total}")
print(f"Training samples: {len(train)}")
print(f"Testing samples: {len(test)}")
print(f"Number of classes: {len(classes)}")
print(f"Class imbalance: {imbalance_ratio:.2f}:1")
print(f"Shared parent comments: {len(shared_parents)}")
print(f"Shared replies: {len(shared_replies)}")
print(f"Shared IDs: {len(shared_ids)}")

print("\nResults directory:")
print(RESULTS_DIR)

print("\nFigures directory:")
print(FIGURES_DIR)

print("\nDataset audit completed successfully.")
