"""
SarcasmLens - Phase 3

Human Annotation Agreement and Model Error Analysis

- Individual annotator distributions
- Pairwise Cohen's Kappa
- Fleiss' Kappa
- Annotation entropy
- Majority vote agreement
- Ground-truth consistency
- Human disagreement vs. model errors
- Ambiguity reason analysis
"""

from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import cohen_kappa_score
from scipy.stats import spearmanr, fisher_exact


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

ANNOTATION_DIR = DATA_DIR / "annotations"

COMPETITION_DIR = ROOT / "results" / "competition"

RESULTS_DIR = ROOT / "results" / "annotations"

FIGURES_DIR = RESULTS_DIR / "figures"

PRIVATE_DIR = RESULTS_DIR / "private"

for directory in [
    RESULTS_DIR,
    FIGURES_DIR,
    PRIVATE_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 2. CONFIGURATION
# ============================================================

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

DISPLAY_LABELS = [
    "Non-sarcastic",
    "Ambiguous",
    "Sarcastic",
]

N_ANNOTATORS = 5

ANNOTATORS = [
    f"annotator{i}"
    for i in range(1, N_ANNOTATORS + 1)
]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 3. HELPERS
# ============================================================

def section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Saved figure:", filename)


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={"id": str},
    )


def validate_ids(df, name):

    if df["id"].isna().any():
        raise ValueError(
            f"{name}: missing IDs"
        )

    if not df["id"].is_unique:
        raise ValueError(
            f"{name}: duplicate IDs"
        )


def normalize_labels(series):

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace("–", "-", regex=False)
        .str.replace("non sarcastic", "non-sarcastic",
                     regex=False)
        .replace({
            "nonsarcastic": "non-sarcastic",
            "ambiguous/uncertain": "ambiguous",
            "ambiguous / uncertain": "ambiguous",
        })
    )


def safe_float(value):

    if value is None or pd.isna(value) or not np.isfinite(value):
        return None

    return float(value)


# ============================================================
# 4. LOAD GROUND TRUTH
# ============================================================

section("LOADING FINAL DATASET")

train = read_csv(
    DATA_DIR / "train.csv"
)

test = read_csv(
    DATA_DIR / "test.csv"
)

solution = read_csv(
    DATA_DIR / "solution.csv"
)

for name, df in [
    ("train", train),
    ("test", test),
    ("solution", solution),
]:
    validate_ids(df, name)

assert set(test["id"]) == set(solution["id"])

assert set(train["id"]).isdisjoint(
    set(test["id"])
)

train_truth = train[
    ["id", "ground_truth"]
].copy()

train_truth["split"] = "train"

test_truth = solution[
    ["id", "ground_truth"]
].copy()

test_truth["split"] = "test"

truth = pd.concat(
    [train_truth, test_truth],
    ignore_index=True,
)

validate_ids(truth, "final dataset")

assert len(truth) == 800

assert not truth["ground_truth"].isna().any()

assert set(truth["ground_truth"]) <= set(LABELS)

print("Total dataset samples:", len(truth))
print("Training samples:", len(train_truth))
print("Testing samples:", len(test_truth))


# ============================================================
# 5. LOAD AND VALIDATE ANNOTATIONS
# ============================================================

section("LOADING ANNOTATOR FILES")

annotation_frames = []

distribution_rows = []

for i in range(1, N_ANNOTATORS + 1):

    annotator = f"annotator{i}"

    path = (
        ANNOTATION_DIR
        / f"labeled_data_annotator{i}.csv"
    )

    df = read_csv(path)

    required = {
        "id",
        "label",
        "ambiguity_reason",
    }

    if not required <= set(df.columns):

        raise ValueError(
            f"{path.name}: invalid columns"
        )

    validate_ids(df, annotator)

    if set(df["id"]) != set(truth["id"]):

        raise ValueError(
            f"{annotator}: dataset IDs do not match"
        )

    df["label"] = normalize_labels(
        df["label"]
    )

    if df["label"].isna().any():

        raise ValueError(
            f"{annotator}: missing labels"
        )

    invalid = (
        set(df["label"]) - set(LABELS)
    )

    if invalid:

        raise ValueError(
            f"{annotator}: unexpected labels "
            f"{invalid}"
        )

    df["annotator"] = annotator

    annotation_frames.append(
        df[
            [
                "id",
                "annotator",
                "label",
                "ambiguity_reason",
            ]
        ].copy()
    )

    counts = (
        df["label"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    for label in LABELS:

        distribution_rows.append({
            "annotator": annotator,
            "class": label,
            "count": int(counts[label]),
            "percentage": float(
                counts[label] / len(df) * 100
            ),
        })

    print(
        f"\n[PASS] {annotator}: "
        f"{len(df)} samples"
    )

    print(counts)

annotations = pd.concat(
    annotation_frames,
    ignore_index=True,
)

assert len(annotations) == 4000

print(
    "\nTotal annotation decisions:",
    len(annotations),
)


# ============================================================
# 6. ALIGN ANNOTATORS BY SAMPLE ID
# ============================================================

section("ALIGNING ANNOTATIONS")

wide = annotations.pivot(
    index="id",
    columns="annotator",
    values="label",
)

wide = wide.reindex(
    columns=ANNOTATORS
)

assert wide.shape == (800, 5)

assert not wide.isna().any().any()

wide = wide.reset_index()

agreement = truth.merge(
    wide,
    on="id",
    how="left",
    validate="one_to_one",
)

assert not agreement[
    ANNOTATORS
].isna().any().any()

distribution = pd.DataFrame(
    distribution_rows
)

distribution.to_csv(
    RESULTS_DIR
    / "annotator_label_distribution.csv",
    index=False,
)

print("Aligned annotation matrix:", wide.shape)


# ============================================================
# 7. ANNOTATOR LABEL DISTRIBUTION FIGURE
# ============================================================

distribution_matrix = (
    distribution.pivot(
        index="annotator",
        columns="class",
        values="count",
    )
    .reindex(
        index=ANNOTATORS,
        columns=LABELS,
    )
)

ax = distribution_matrix.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5.5),
    color=[
        "#4676C4",
        "#E6A23C",
        "#D9534F",
    ],
)

ax.set_title(
    "Label Distribution by Annotator"
)

ax.set_xlabel("Annotator")

ax.set_ylabel("Number of annotations")

ax.tick_params(
    axis="x",
    rotation=0,
)

ax.legend(
    DISPLAY_LABELS,
    title="Class",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
)

save_figure(
    ax.get_figure(),
    "annotator_label_distribution.png",
)


# ============================================================
# 8. PAIRWISE COHEN'S KAPPA
# ============================================================

section("PAIRWISE COHEN'S KAPPA")

kappa_matrix = pd.DataFrame(
    np.eye(N_ANNOTATORS),
    index=ANNOTATORS,
    columns=ANNOTATORS,
)

pairwise_rows = []

for a, b in combinations(
    ANNOTATORS,
    2,
):

    kappa = cohen_kappa_score(
        agreement[a],
        agreement[b],
        labels=LABELS,
    )

    observed_agreement = (
        agreement[a] == agreement[b]
    ).mean()

    kappa_matrix.loc[a, b] = kappa

    kappa_matrix.loc[b, a] = kappa

    pairwise_rows.append({
        "annotator_a": a,
        "annotator_b": b,
        "cohen_kappa": kappa,
        "observed_agreement": (
            observed_agreement
        ),
    })

    print(
        f"{a} vs {b}: "
        f"Kappa = {kappa:.6f} | "
        f"Agreement = "
        f"{observed_agreement:.2%}"
    )

pairwise = pd.DataFrame(
    pairwise_rows
)

pairwise.to_csv(
    RESULTS_DIR / "pairwise_agreement.csv",
    index=False,
)

kappa_matrix.to_csv(
    RESULTS_DIR / "cohen_kappa_matrix.csv"
)

mean_cohen = pairwise[
    "cohen_kappa"
].mean()

print(
    "\nMean pairwise Cohen's Kappa:",
    round(mean_cohen, 6),
)

fig, ax = plt.subplots(
    figsize=(7, 6)
)

sns.heatmap(
    kappa_matrix,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax,
)

ax.set_title(
    "Pairwise Cohen's Kappa"
)

ax.tick_params(
    axis="x",
    rotation=25,
)

ax.tick_params(
    axis="y",
    rotation=0,
)

save_figure(
    fig,
    "cohen_kappa_heatmap.png",
)


# ============================================================
# 9. COUNT VOTES PER CLASS
# ============================================================

section("ANNOTATION VOTE ANALYSIS")

for label in LABELS:

    agreement[f"votes_{label}"] = (
        agreement[ANNOTATORS]
        .eq(label)
        .sum(axis=1)
    )

VOTE_COLS = [
    f"votes_{label}"
    for label in LABELS
]

vote_counts = agreement[
    VOTE_COLS
].to_numpy(dtype=np.int64)

assert np.all(
    vote_counts.sum(axis=1)
    == N_ANNOTATORS
)

agreement["max_votes"] = (
    vote_counts.max(axis=1)
)

agreement["agreement_ratio"] = (
    agreement["max_votes"]
    / N_ANNOTATORS
)

agreement["unanimous"] = (
    agreement["max_votes"]
    == N_ANNOTATORS
)

agreement["has_disagreement"] = (
    ~agreement["unanimous"]
)

agreement["has_strict_majority"] = (
    agreement["max_votes"]
    >= 3
)

# A 2-2-1 vote has no strict majority.
# Do not resolve ties arbitrarily.

agreement["majority_vote"] = [
    LABELS[int(np.argmax(row))]
    if row.max() >= 3
    else "no-majority"
    for row in vote_counts
]

agreement["ground_truth_votes"] = [
    row[LABELS.index(label)]
    for row, label in zip(
        vote_counts,
        agreement["ground_truth"],
    )
]

agreement["ground_truth_vote_ratio"] = (
    agreement["ground_truth_votes"]
    / N_ANNOTATORS
)

agreement["majority_matches_ground_truth"] = (
    agreement["majority_vote"]
    == agreement["ground_truth"]
)


# ============================================================
# 10. FLEISS' KAPPA
# ============================================================

section("FLEISS' KAPPA")


def fleiss_kappa(counts):

    counts = np.asarray(
        counts,
        dtype=float,
    )

    n_items = counts.shape[0]

    n_raters = counts.sum(axis=1)[0]

    assert np.all(
        counts.sum(axis=1)
        == n_raters
    )

    category_proportions = (
        counts.sum(axis=0)
        / (n_items * n_raters)
    )

    item_agreement = (
        np.sum(counts ** 2, axis=1)
        - n_raters
    ) / (
        n_raters * (n_raters - 1)
    )

    observed = item_agreement.mean()

    expected = np.sum(
        category_proportions ** 2
    )

    if np.isclose(expected, 1):

        return np.nan, observed, expected

    kappa = (
        observed - expected
    ) / (
        1 - expected
    )

    return kappa, observed, expected


fleiss, observed, expected = fleiss_kappa(
    vote_counts
)

print(f"Fleiss' Kappa: {fleiss:.6f}")

print(
    f"Observed agreement: {observed:.6f}"
)

print(
    f"Expected agreement: {expected:.6f}"
)


# ============================================================
# 11. NORMALIZED ANNOTATION ENTROPY
# ============================================================

# 0 = unanimous agreement.
# Higher values indicate more dispersed votes.

probabilities = (
    np.asarray(vote_counts, dtype=np.float64) / N_ANNOTATORS
)

log_probabilities = np.zeros_like(
    probabilities,
    dtype=float,
)

np.log(
    probabilities,
    out=log_probabilities,
    where=probabilities > 0,
)

entropy = -np.sum(
    probabilities * log_probabilities,
    axis=1,
)

agreement["annotation_entropy"] = (
    entropy / np.log(len(LABELS))
)

agreement["agreement_level"] = (
    agreement["max_votes"].map({
        5: "Unanimous (5/5)",
        4: "Strong majority (4/5)",
        3: "Weak majority (3/5)",
        2: "No majority (2/5)",
    })
)

AGREEMENT_ORDER = [
    "Unanimous (5/5)",
    "Strong majority (4/5)",
    "Weak majority (3/5)",
    "No majority (2/5)",
]


# ============================================================
# 12. AGREEMENT DISTRIBUTION
# ============================================================

section("HUMAN AGREEMENT DISTRIBUTION")

agreement_distribution = (
    agreement["agreement_level"]
    .value_counts()
    .reindex(
        AGREEMENT_ORDER,
        fill_value=0,
    )
)

print(agreement_distribution)

agreement_distribution.rename(
    "samples"
).to_csv(
    RESULTS_DIR
    / "agreement_distribution.csv"
)

fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

bars = ax.bar(
    agreement_distribution.index,
    agreement_distribution.values,
    color=[
        "#27866B",
        "#4676C4",
        "#E6A23C",
        "#D9534F",
    ],
)

ax.bar_label(
    bars,
    padding=4,
)

ax.set_ylabel("Number of samples")

ax.set_title(
    "Human Annotation Agreement"
)

ax.tick_params(
    axis="x",
    rotation=15,
)

ax.margins(y=0.15)

save_figure(
    fig,
    "agreement_distribution.png",
)


# ============================================================
# 13. GROUND-TRUTH CONSISTENCY
# ============================================================

section("GROUND-TRUTH CONSISTENCY")

strict_majority = agreement[
    agreement["has_strict_majority"]
]

mismatches = strict_majority[
    ~strict_majority[
        "majority_matches_ground_truth"
    ]
]

no_majority = agreement[
    ~agreement["has_strict_majority"]
]

print(
    "Samples with strict majority:",
    len(strict_majority),
)

print(
    "Samples without strict majority:",
    len(no_majority),
)

print(
    "Strict majority matches ground truth:",
    int(
        strict_majority[
            "majority_matches_ground_truth"
        ].sum()
    ),
)

print(
    "Strict majority differs from ground truth:",
    len(mismatches),
)

# Differences are flagged for review.
# The official ground truth is never changed.

mismatches.to_csv(
    PRIVATE_DIR
    / "ground_truth_majority_mismatches.csv",
    index=False,
)

no_majority.to_csv(
    PRIVATE_DIR
    / "no_majority_samples.csv",
    index=False,
)


# ============================================================
# 14. AGREEMENT BY GROUND-TRUTH CLASS
# ============================================================

agreement_by_class = (
    agreement.groupby("ground_truth")
    .agg(
        samples=("id", "count"),
        unanimous=("unanimous", "sum"),
        mean_agreement_ratio=(
            "agreement_ratio",
            "mean",
        ),
        mean_entropy=(
            "annotation_entropy",
            "mean",
        ),
        disagreement_rate=(
            "has_disagreement",
            "mean",
        ),
    )
    .reindex(LABELS)
    .reset_index()
)

agreement_by_class.to_csv(
    RESULTS_DIR / "agreement_by_class.csv",
    index=False,
)

print("\nAgreement by class:")

print(
    agreement_by_class.round(4)
    .to_string(index=False)
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

bars = ax.bar(
    DISPLAY_LABELS,
    agreement_by_class[
        "disagreement_rate"
    ] * 100,
    color=[
        "#4676C4",
        "#E6A23C",
        "#D9534F",
    ],
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4,
)

ax.set_ylim(0, 110)

ax.set_ylabel(
    "Samples with disagreement (%)"
)

ax.set_title(
    "Human Disagreement by Class"
)

save_figure(
    fig,
    "disagreement_by_class.png",
)


# ============================================================
# 15. AGREEMENT BY DATASET SPLIT
# ============================================================

split_rows = []

for split_name in ["train", "test"]:

    subset = agreement[
        agreement["split"] == split_name
    ]

    split_kappa, split_observed, _ = (
        fleiss_kappa(
            subset[VOTE_COLS].to_numpy(dtype=np.int64)
        )
    )

    split_rows.append({
        "split": split_name,
        "samples": len(subset),
        "fleiss_kappa": split_kappa,
        "observed_agreement": split_observed,
        "unanimous_rate": (
            subset["unanimous"].mean()
        ),
        "mean_entropy": (
            subset["annotation_entropy"].mean()
        ),
    })

pd.DataFrame(split_rows).to_csv(
    RESULTS_DIR / "agreement_by_split.csv",
    index=False,
)


# ============================================================
# 16. JOIN HUMAN AGREEMENT AND MODEL ERRORS
# ============================================================

section("HUMAN DISAGREEMENT VS MODEL ERRORS")

error_path = (
    COMPETITION_DIR
    / "errors"
    / "all_test_predictions.csv"
)

model_errors = read_csv(error_path)

validate_ids(
    model_errors,
    "model errors",
)

human_test = agreement[
    agreement["split"] == "test"
].copy()

assert set(model_errors["id"]) == set(
    human_test["id"]
)

assert (
    model_errors.set_index("id")[
        "ground_truth"
    ].sort_index()
    .equals(
        human_test.set_index("id")[
            "ground_truth"
        ].sort_index()
    )
)

combined = human_test.merge(
    model_errors.drop(
        columns=["ground_truth"]
    ),
    on="id",
    how="inner",
    validate="one_to_one",
)

assert len(combined) == 160

N_MODELS = 6

# Convert CSV-backed values to native numeric types.
wrong_counts = pd.to_numeric(combined["models_wrong"], errors="raise").to_numpy(dtype=np.float64)
if not np.isfinite(wrong_counts).all() or not np.equal(wrong_counts, np.floor(wrong_counts)).all():
    raise ValueError("Invalid model error counts")
combined["models_wrong"] = wrong_counts.astype(np.int64)
combined["error_rate"] = combined["models_wrong"] / N_MODELS

assert combined["models_wrong"].between(
    0,
    N_MODELS,
).all()

combined["common_mistake"] = (
    combined["models_wrong"] >= 4
)

combined["all_models_wrong"] = (
    combined["models_wrong"] == N_MODELS
)

combined["all_models_correct"] = (
    combined["models_wrong"] == 0
)

combined.to_csv(
    PRIVATE_DIR
    / "human_model_comparison.csv",
    index=False,
)

common = combined[
    combined["common_mistake"]
].copy()

common.to_csv(
    PRIVATE_DIR
    / "common_mistakes_with_annotations.csv",
    index=False,
)

print("Test samples:", len(combined))

print(
    "Common mistakes:",
    len(common),
)

print(
    "Common mistakes with human disagreement:",
    int(common["has_disagreement"].sum()),
)

print(
    "Common mistakes with unanimous labels:",
    int(common["unanimous"].sum()),
)


# ============================================================
# 17. ERROR RATE BY HUMAN AGREEMENT LEVEL
# ============================================================

error_by_agreement = (
    combined.groupby("agreement_level")
    .agg(
        samples=("id", "count"),
        mean_models_wrong=(
            "models_wrong",
            "mean",
        ),
        mean_model_error_rate=(
            "error_rate",
            "mean",
        ),
        common_mistakes=(
            "common_mistake",
            "sum",
        ),
        common_mistake_rate=(
            "common_mistake",
            "mean",
        ),
    )
    .reindex(AGREEMENT_ORDER)
    .reset_index()
)

error_by_agreement["samples"] = (
    error_by_agreement["samples"]
    .fillna(0)
    .astype(int)
)

error_by_agreement.to_csv(
    RESULTS_DIR
    / "model_errors_by_human_agreement.csv",
    index=False,
)

print("\nModel errors by human agreement:")

print(
    error_by_agreement.round(4)
    .to_string(index=False)
)

plot_data = error_by_agreement[
    error_by_agreement["samples"] > 0
].copy()

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)

xlabels = [
    f"{level}\n(n={n})"
    for level, n in zip(
        plot_data["agreement_level"],
        plot_data["samples"],
    )
]

bars = ax.bar(
    xlabels,
    plot_data["mean_model_error_rate"] * 100,
    color="#4676C4",
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4,
)

ax.set_ylim(0, 110)

ax.set_ylabel(
    "Mean model error rate (%)"
)

ax.set_title(
    "Model Errors vs. Human Agreement"
)

ax.tick_params(
    axis="x",
    rotation=10,
)

save_figure(
    fig,
    "model_errors_by_human_agreement.png",
)


# ============================================================
# 18. STATISTICAL ASSOCIATION
# ============================================================

section("STATISTICAL ASSOCIATION")

rho, spearman_p = spearmanr(
    combined["annotation_entropy"].to_numpy(dtype=np.float64),
    combined["models_wrong"].to_numpy(dtype=np.int64),
)

contingency = pd.crosstab(
    combined["has_disagreement"],
    combined["common_mistake"],
).reindex(
    index=[False, True],
    columns=[False, True],
    fill_value=0,
)

contingency.to_csv(
    RESULTS_DIR
    / "disagreement_error_contingency.csv"
)

odds_ratio, fisher_p = fisher_exact(
    contingency.to_numpy(dtype=np.int64)
)

print(
    f"Spearman correlation: {rho:.6f}"
)

print(
    f"Spearman p-value: {spearman_p:.6f}"
)

print(
    f"Fisher odds ratio: {odds_ratio:.6f}"
)

print(
    f"Fisher p-value: {fisher_p:.6f}"
)

print("\nContingency table:")

print(contingency)

# Exploratory associations only.
# These do not establish causality.

fig, ax = plt.subplots(
    figsize=(8, 5.5)
)

entropy_points = (
    combined.groupby(
        [
            "annotation_entropy",
            "models_wrong",
        ]
    )
    .size()
    .reset_index(name="count")
)

scatter = ax.scatter(
    entropy_points["annotation_entropy"],
    entropy_points["models_wrong"],
    s=entropy_points["count"] * 15 + 20,
    color="#4676C4",
    alpha=0.65,
    edgecolor="white",
)

ax.set_xlabel(
    "Normalized annotation entropy"
)

ax.set_ylabel(
    "Number of models predicting incorrectly"
)

ax.set_yticks(
    range(N_MODELS + 1)
)

ax.set_xlim(-0.05, 1.05)

ax.set_title(
    "Human Disagreement and Model Difficulty"
)

ax.text(
    0.02,
    0.97,
    f"Spearman rho = {rho:.3f}",
    transform=ax.transAxes,
    va="top",
)

save_figure(
    fig,
    "entropy_vs_model_errors.png",
)


# ============================================================
# 19. AMBIGUITY REASONS
# ============================================================

section("AMBIGUITY REASON ANALYSIS")

reasons = annotations[
    annotations["label"] == "ambiguous"
].copy()

reasons["ambiguity_reason"] = (
    reasons["ambiguity_reason"]
    .fillna("")
    .astype(str)
    .str.strip()
)

reasons = reasons[
    reasons["ambiguity_reason"] != ""
]

reasons = reasons.merge(
    truth,
    on="id",
    how="left",
    validate="many_to_one",
)

reasons = reasons.merge(
    combined[
        ["id", "common_mistake"]
    ],
    on="id",
    how="left",
    validate="many_to_one",
)

reasons.to_csv(
    PRIVATE_DIR / "ambiguity_reasons.csv",
    index=False,
)

common_reasons = reasons[
    reasons["common_mistake"].eq(True)
].copy()

common_reasons.to_csv(
    PRIVATE_DIR
    / "common_mistake_ambiguity_reasons.csv",
    index=False,
)

print(
    "Ambiguous annotations with reasons:",
    len(reasons),
)

print(
    "Reasons associated with common mistakes:",
    len(common_reasons),
)

print(
    "Common mistake samples with reasons:",
    common_reasons["id"].nunique(),
)

# Reasons may contain free-text comments.
# Keep them private until manually reviewed.


# ============================================================
# 20. SAVE FINAL AGREEMENT TABLE
# ============================================================

agreement.to_csv(
    PRIVATE_DIR
    / "all_sample_annotations.csv",
    index=False,
)

unanimous_count = int(
    agreement["unanimous"].sum()
)

disagreement_count = int(
    agreement["has_disagreement"].sum()
)

common_disagreement_count = int(
    common["has_disagreement"].sum()
)

non_common = combined[
    ~combined["common_mistake"]
]

summary = {
    "dataset_samples": len(agreement),
    "annotators": N_ANNOTATORS,
    "annotation_decisions": len(annotations),

    "mean_pairwise_cohen_kappa": (
        safe_float(mean_cohen)
    ),

    "fleiss_kappa": safe_float(fleiss),

    "observed_pairwise_agreement": (
        safe_float(observed)
    ),

    "expected_pairwise_agreement": (
        safe_float(expected)
    ),

    "unanimous_samples": unanimous_count,

    "unanimous_percentage": (
        unanimous_count
        / len(agreement) * 100
    ),

    "disagreement_samples": (
        disagreement_count
    ),

    "strict_majority_samples": (
        len(strict_majority)
    ),

    "no_majority_samples": (
        len(no_majority)
    ),

    "majority_ground_truth_mismatches": (
        len(mismatches)
    ),

    "test_samples": len(combined),

    "test_samples_with_disagreement": int(
        combined["has_disagreement"].sum()
    ),

    "common_mistakes": len(common),

    "common_mistakes_with_disagreement": (
        common_disagreement_count
    ),

    "common_mistakes_with_unanimous_labels": int(
        common["unanimous"].sum()
    ),

    "common_mistake_disagreement_rate": (
        safe_float(
            common["has_disagreement"].mean()
        )
    ),

    "other_samples_disagreement_rate": (
        safe_float(
            non_common[
                "has_disagreement"
            ].mean()
        )
    ),

    "spearman_entropy_vs_model_errors": (
        safe_float(rho)
    ),

    "spearman_p_value": (
        safe_float(spearman_p)
    ),

    "fisher_odds_ratio": (
        safe_float(odds_ratio)
    ),

    "fisher_p_value": (
        safe_float(fisher_p)
    ),

    "ambiguous_annotations_with_reasons": (
        len(reasons)
    ),

    "fisher_odds_ratio_infinite": bool(np.isinf(odds_ratio)),

    "common_mistake_samples_with_reasons": int(
        common_reasons["id"].nunique()
    ),
}

with (
    RESULTS_DIR / "annotation_summary.json"
).open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
    )


# ============================================================
# 21. FINAL REPORT
# ============================================================

section("ANNOTATION ANALYSIS COMPLETED")

print(
    json.dumps(
        summary,
        indent=4,
        ensure_ascii=False,
    )
)

print("\nResults directory:")
print(RESULTS_DIR)

print("\nFigures directory:")
print(FIGURES_DIR)

print("\nPrivate analysis directory:")
print(PRIVATE_DIR)

print(
    "\nAnnotation analysis completed successfully."
)
