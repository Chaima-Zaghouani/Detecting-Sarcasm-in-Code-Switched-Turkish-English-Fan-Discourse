
"""
SarcasmLens - Phase 3
Qualitative error analysis.

Combine:
- Original test samples
- Official ground-truth labels
- Six competition models
- Five human annotations
- Original Phase 2a ML baseline
- Full-test ChatGPT predictions
- Annotation ambiguity reasons

Generate aggregate statistics and private review files.
No training or modification of the original dataset.
"""

import json
from pathlib import Path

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

COMPETITION_DIR = (
    ROOT / "results" / "competition" / "errors"
)

ANNOTATION_DIR = (
    ROOT / "results" / "annotations" / "private"
)

LLM_DIR = (
    ROOT / "results" / "llm" / "private"
)

BASELINE_DIR = (
    ROOT / "baselines" / "reproduced"
)

RESULTS_DIR = (
    ROOT / "results" / "qualitative"
)

PRIVATE_DIR = RESULTS_DIR / "private"
FIGURES_DIR = RESULTS_DIR / "figures"

for directory in [
    RESULTS_DIR,
    PRIVATE_DIR,
    FIGURES_DIR,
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

COMPETITION_MODELS = [
    "jayden_run1",
    "jayden_run2",
    "jayden_run3",
    "abdulhakim_run1",
    "belhassen_run1",
    "belhassen_run3",
]

MODEL_NAMES = {
    "jayden_run1": "Jayden Run 1",
    "jayden_run2": "Jayden Run 2",
    "jayden_run3": "Jayden Run 3",
    "abdulhakim_run1": "Abdulhakim Run 1",
    "belhassen_run1": "Belhassen Run 1",
    "belhassen_run3": "Belhassen Run 3",
    "phase2a_ml": "Phase 2a ML",
    "chatgpt": "ChatGPT",
    "majority_baseline": "Majority baseline",
}

ANALYSIS_MODELS = COMPETITION_MODELS + [
    "phase2a_ml",
    "chatgpt",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype={"id": str},
        encoding="utf-8-sig",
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


def validate_labels(series, name):

    if series.isna().any():
        raise ValueError(
            f"{name}: missing labels"
        )

    invalid = set(series) - set(LABELS)

    if invalid:
        raise ValueError(
            f"{name}: invalid labels {invalid}"
        )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def save_private(df, filename):

    df.to_csv(
        PRIVATE_DIR / filename,
        index=False,
        encoding="utf-8-sig",
    )


def verify_ground_truth(df, name, reference):

    aligned = (
        df.set_index("id")
        .loc[reference.index, "ground_truth"]
    )

    if not np.array_equal(
        aligned.to_numpy(),
        reference.to_numpy(),
    ):
        raise ValueError(
            f"{name}: ground-truth mismatch"
        )

# ============================================================
# 4. LOAD ALL DATA
# ============================================================

print("=" * 75)
print("SARCASMLENS QUALITATIVE ERROR ANALYSIS")
print("=" * 75)

test = read_csv(
    DATA_DIR / "test.csv"
)

solution = read_csv(
    DATA_DIR / "solution.csv"
)

competition = read_csv(
    COMPETITION_DIR / "all_test_predictions.csv"
)

common_reference = read_csv(
    COMPETITION_DIR / "common_mistakes.csv"
)

human = read_csv(
    ANNOTATION_DIR / "human_model_comparison.csv"
)

human_common_reference = read_csv(
    ANNOTATION_DIR
    / "common_mistakes_with_annotations.csv"
)

reasons = read_csv(
    ANNOTATION_DIR / "ambiguity_reasons.csv"
)

llm = read_csv(
    LLM_DIR / "all_test_predictions.csv"
)

baseline = read_csv(
    BASELINE_DIR / "baseline_tfidf_logreg.csv"
)

sources = {
    "Test": test,
    "Solution": solution,
    "Competition": competition,
    "Human annotations": human,
    "ChatGPT": llm,
    "Phase 2a ML": baseline,
}

for name, df in sources.items():

    validate_ids(df, name)

    assert len(df) == 160, (
        f"{name}: expected 160 samples"
    )

    assert set(df["id"]) == set(test["id"]), (
        f"{name}: ID mismatch"
    )

    print(
        f"[PASS] {name}: {len(df)} samples"
    )

validate_ids(
    common_reference,
    "Common mistakes",
)

validate_ids(
    human_common_reference,
    "Human common mistakes",
)

assert len(common_reference) == 22

assert set(common_reference["id"]) == set(
    human_common_reference["id"]
)

validate_labels(
    solution["ground_truth"],
    "Official ground truth",
)

official_truth = (
    solution.set_index("id")["ground_truth"]
)

for name, df in [
    ("Competition", competition),
    ("Human annotations", human),
    ("ChatGPT", llm),
]:
    verify_ground_truth(
        df,
        name,
        official_truth,
    )

print("[PASS] Ground-truth consistency verified")

# ============================================================
# 5. MERGE DATA SOURCES
# ============================================================

solution["Usage"] = (
    solution["Usage"]
    .astype(str)
    .str.strip()
    .str.lower()
)

analysis = test.merge(
    solution,
    on="id",
    validate="one_to_one",
)

competition_columns = [
    "id",
    "models_wrong",
    "models_correct",
    "error_rate",
]

competition_columns += [
    f"{model}_prediction"
    for model in COMPETITION_MODELS
]

competition_columns += [
    "majority_baseline_prediction"
]

analysis = analysis.merge(
    competition[competition_columns],
    on="id",
    validate="one_to_one",
)

human_columns = [
    "id",
    "annotator1",
    "annotator2",
    "annotator3",
    "annotator4",
    "annotator5",
    "votes_non-sarcastic",
    "votes_ambiguous",
    "votes_sarcastic",
    "max_votes",
    "agreement_ratio",
    "unanimous",
    "has_disagreement",
    "majority_vote",
    "ground_truth_votes",
    "annotation_entropy",
    "agreement_level",
]

analysis = analysis.merge(
    human[human_columns],
    on="id",
    validate="one_to_one",
)

analysis = analysis.merge(
    llm[
        ["id", "prediction"]
    ].rename(
        columns={
            "prediction": "chatgpt_prediction"
        }
    ),
    on="id",
    validate="one_to_one",
)

analysis = analysis.merge(
    baseline[
        ["id", "ground_truth"]
    ].rename(
        columns={
            "ground_truth":
                "phase2a_ml_prediction"
        }
    ),
    on="id",
    validate="one_to_one",
)

assert len(analysis) == 160

assert analysis["id"].is_unique

# ============================================================
# 6. COMPUTE MODEL ERROR INDICATORS
# ============================================================

for model in ANALYSIS_MODELS + [
    "majority_baseline"
]:

    prediction_column = (
        f"{model}_prediction"
    )

    validate_labels(
        analysis[prediction_column],
        model,
    )

    analysis[f"{model}_wrong"] = (
        analysis[prediction_column]
        != analysis["ground_truth"]
    )

competition_error_columns = [
    f"{model}_wrong"
    for model in COMPETITION_MODELS
]

analysis["competition_models_wrong"] = (
    analysis[competition_error_columns]
    .sum(axis=1)
)

assert np.array_equal(
    analysis["competition_models_wrong"]
    .to_numpy(dtype=int),
    analysis["models_wrong"]
    .to_numpy(dtype=int),
)

analysis["all_eight_models_wrong"] = (
    analysis[
        [
            f"{model}_wrong"
            for model in ANALYSIS_MODELS
        ]
    ].sum(axis=1)
)

# Keep the original definition of common mistakes.

analysis["common_mistake"] = (
    analysis["competition_models_wrong"] >= 4
)

analysis["all_six_wrong"] = (
    analysis["competition_models_wrong"] == 6
)

analysis["all_six_correct"] = (
    analysis["competition_models_wrong"] == 0
)

assert set(
    analysis.loc[
        analysis["common_mistake"],
        "id",
    ]
) == set(common_reference["id"])

assert int(
    analysis["common_mistake"].sum()
) == 22

assert int(
    analysis["all_six_wrong"].sum()
) == 15

assert int(
    analysis["jayden_run1_wrong"].sum()
) == 22

assert int(
    analysis["chatgpt_wrong"].sum()
) == 54

print("\n[PASS] All model errors verified")

# ============================================================
# 7. ATTACH HUMAN AMBIGUITY REASONS
# ============================================================

test_reasons = reasons.loc[
    reasons["id"].isin(analysis["id"])
].copy()

test_reasons = test_reasons.dropna(
    subset=["ambiguity_reason"]
)

test_reasons["ambiguity_reason"] = (
    test_reasons["ambiguity_reason"]
    .astype(str)
    .str.strip()
)

test_reasons = test_reasons.loc[
    test_reasons["ambiguity_reason"] != ""
]

test_reasons["annotated_reason"] = (
    test_reasons["annotator"].astype(str)
    + ": "
    + test_reasons["ambiguity_reason"]
)

reason_summary = (
    test_reasons.groupby("id")
    .agg(
        ambiguity_reason_count=(
            "annotated_reason",
            "size",
        ),
        human_ambiguity_reasons=(
            "annotated_reason",
            lambda values: " | ".join(values),
        ),
    )
    .reset_index()
)

analysis = analysis.merge(
    reason_summary,
    on="id",
    how="left",
    validate="one_to_one",
)

analysis["ambiguity_reason_count"] = (
    analysis["ambiguity_reason_count"]
    .fillna(0)
    .astype(int)
)

analysis["human_ambiguity_reasons"] = (
    analysis["human_ambiguity_reasons"]
    .fillna("")
)

# ============================================================
# 8. SELECT IMPORTANT ERROR SUBSETS
# ============================================================

common_mistakes = analysis.loc[
    analysis["common_mistake"]
].copy()

all_six_wrong = analysis.loc[
    analysis["all_six_wrong"]
].copy()

sarcastic_samples = analysis.loc[
    analysis["ground_truth"] == "sarcastic"
].copy()

selected_model_errors = analysis.loc[
    analysis["jayden_run1_wrong"]
].copy()

chatgpt_errors = analysis.loc[
    analysis["chatgpt_wrong"]
].copy()

chatgpt_false_sarcasm = analysis.loc[
    (
        analysis["chatgpt_prediction"]
        == "sarcastic"
    )
    & (
        analysis["ground_truth"]
        != "sarcastic"
    )
].copy()

chatgpt_rescues = analysis.loc[
    analysis["jayden_run1_wrong"]
    & ~analysis["chatgpt_wrong"]
].copy()

selected_model_rescues = analysis.loc[
    ~analysis["jayden_run1_wrong"]
    & analysis["chatgpt_wrong"]
].copy()

both_wrong = analysis.loc[
    analysis["jayden_run1_wrong"]
    & analysis["chatgpt_wrong"]
].copy()

both_correct = analysis.loc[
    ~analysis["jayden_run1_wrong"]
    & ~analysis["chatgpt_wrong"]
].copy()

assert len(sarcastic_samples) == 2

assert len(chatgpt_false_sarcasm) == 25

subsets = {
    "common_mistakes": common_mistakes,
    "all_six_wrong": all_six_wrong,
    "sarcastic_samples": sarcastic_samples,
    "selected_model_errors": selected_model_errors,
    "chatgpt_errors": chatgpt_errors,
    "chatgpt_false_sarcasm": chatgpt_false_sarcasm,
    "chatgpt_rescues": chatgpt_rescues,
    "selected_model_rescues": selected_model_rescues,
    "both_wrong": both_wrong,
    "both_correct": both_correct,
}

save_private(
    analysis,
    "complete_qualitative_analysis.csv",
)

for name, df in subsets.items():

    save_private(
        df,
        f"{name}.csv",
    )

    print(
        f"{name}: {len(df)} samples"
    )

# ============================================================
# 9. ERROR TRANSITION ANALYSIS
# ============================================================

transition_rows = []

for model in ANALYSIS_MODELS + [
    "majority_baseline"
]:

    for actual in LABELS:

        for predicted in LABELS:

            count = int(
                (
                    (
                        analysis["ground_truth"]
                        == actual
                    )
                    & (
                        analysis[f"{model}_prediction"]
                        == predicted
                    )
                ).sum()
            )

            transition_rows.append({
                "model_id": model,
                "model_name": MODEL_NAMES[model],
                "actual": actual,
                "predicted": predicted,
                "count": count,
                "is_error": actual != predicted,
            })

transitions = pd.DataFrame(
    transition_rows
)

transitions.to_csv(
    RESULTS_DIR / "error_transitions.csv",
    index=False,
)

error_types = transitions.loc[
    transitions["is_error"]
].copy()

error_types["error_type"] = (
    error_types["actual"]
    + " -> "
    + error_types["predicted"]
)

error_types.to_csv(
    RESULTS_DIR / "error_types_by_model.csv",
    index=False,
)

# ============================================================
# 10. MODEL ERRORS BY TRUE CLASS
# ============================================================

class_rows = []

for model in ANALYSIS_MODELS:

    for label in LABELS:

        subset = analysis.loc[
            analysis["ground_truth"] == label
        ]

        errors = int(
            subset[f"{model}_wrong"].sum()
        )

        class_rows.append({
            "model_id": model,
            "model_name": MODEL_NAMES[model],
            "class": label,
            "samples": len(subset),
            "errors": errors,
            "error_rate": errors / len(subset),
        })

class_errors = pd.DataFrame(
    class_rows
)

class_errors.to_csv(
    RESULTS_DIR / "errors_by_class.csv",
    index=False,
)

# ============================================================
# 11. MODEL ERRORS BY HUMAN AGREEMENT
# ============================================================

agreement_rows = []

for model in ANALYSIS_MODELS:

    for level, subset in analysis.groupby(
        "agreement_level"
    ):

        errors = int(
            subset[f"{model}_wrong"].sum()
        )

        agreement_rows.append({
            "model_id": model,
            "model_name": MODEL_NAMES[model],
            "agreement_level": level,
            "samples": len(subset),
            "errors": errors,
            "error_rate": errors / len(subset),
        })

agreement_errors = pd.DataFrame(
    agreement_rows
)

agreement_errors.to_csv(
    RESULTS_DIR / "errors_by_human_agreement.csv",
    index=False,
)

# ============================================================
# 12. SELECTED MODEL VS CHATGPT
# ============================================================

comparison = pd.DataFrame([
    {
        "outcome": "Both correct",
        "samples": len(both_correct),
    },
    {
        "outcome": "Only SarcasmLens V1 correct",
        "samples": len(selected_model_rescues),
    },
    {
        "outcome": "Only ChatGPT correct",
        "samples": len(chatgpt_rescues),
    },
    {
        "outcome": "Both incorrect",
        "samples": len(both_wrong),
    },
])

comparison["percentage"] = (
    comparison["samples"] / len(analysis) * 100
)

assert comparison["samples"].sum() == 160

comparison.to_csv(
    RESULTS_DIR / "v1_vs_chatgpt.csv",
    index=False,
)

print("\nSarcasmLens V1 vs ChatGPT:")

print(
    comparison.to_string(index=False)
)

# ============================================================
# 13. PREPARE MANUAL QUALITATIVE REVIEW
# ============================================================

# Review all common mistakes, selected-model errors,
# and false-positive sarcasm predictions from ChatGPT.
# Deduplicate overlapping samples.

review_mask = (
    analysis["common_mistake"]
    | analysis["jayden_run1_wrong"]
    | (analysis["ground_truth"] == "sarcastic")
    | (
        (analysis["chatgpt_prediction"] == "sarcastic")
        & (analysis["ground_truth"] != "sarcastic")
    )
)

review = analysis.loc[
    review_mask
].copy()

review["review_priority"] = np.select(
    [
        review["ground_truth"] == "sarcastic",
        review["all_six_wrong"],
        review["common_mistake"],
        review["jayden_run1_wrong"],
    ],
    [
        1,
        2,
        3,
        4,
    ],
    default=5,
)

review = review.sort_values(
    [
        "review_priority",
        "competition_models_wrong",
        "annotation_entropy",
        "id",
    ],
    ascending=[
        True,
        False,
        False,
        True,
    ],
)

review_columns = [
    "id",
    "review_priority",
    "platform",
    "parent_comment",
    "reply",
    "ground_truth",
    "jayden_run1_prediction",
    "jayden_run2_prediction",
    "phase2a_ml_prediction",
    "chatgpt_prediction",
    "competition_models_wrong",
    "annotator1",
    "annotator2",
    "annotator3",
    "annotator4",
    "annotator5",
    "agreement_level",
    "annotation_entropy",
    "human_ambiguity_reasons",
]

review = review[review_columns].copy()

# Leave these fields empty for actual human review.
# Do not invent explanations from model predictions.

review["review_status"] = "pending"
review["primary_error_category"] = ""
review["secondary_error_category"] = ""
review["reviewer_explanation"] = ""
review["context_required"] = ""
review["augmentation_recommendation"] = ""
review["public_example_permission"] = "unverified"

review_path = (
    PRIVATE_DIR / "manual_error_review.csv"
)

# Preserve completed manual annotations on reruns.

if not review_path.exists():

    save_private(
        review,
        "manual_error_review.csv",
    )

    print(
        "\n[PASS] Manual review template created"
    )

else:

    existing_review = read_csv(review_path)

    validate_ids(
        existing_review,
        "Existing manual review",
    )

    assert set(existing_review["id"]) == set(
        review["id"]
    ), "Existing review IDs differ"

    print(
        "\n[PASS] Existing manual review preserved"
    )

# ============================================================
# 14. REVIEW CATEGORY CODEBOOK
# ============================================================

codebook = pd.DataFrame([
    {
        "category": "context_dependency",
        "definition":
            "The intended meaning depends on the "
            "parent comment or conversational context.",
    },
    {
        "category": "literal_vs_intended_meaning",
        "definition":
            "The literal wording contrasts with "
            "the likely intended meaning.",
    },
    {
        "category": "negative_sentiment_confusion",
        "definition":
            "Direct criticism or negative sentiment "
            "may be confused with sarcasm.",
    },
    {
        "category": "positive_sentiment_confusion",
        "definition":
            "Praise or positive wording may be "
            "interpreted literally despite irony.",
    },
    {
        "category": "code_switching",
        "definition":
            "Interpretation depends on the interaction "
            "between Turkish and English expressions.",
    },
    {
        "category": "slang_or_idiom",
        "definition":
            "Informal language, idioms, cultural "
            "references or domain-specific expressions.",
    },
    {
        "category": "emoji_or_punctuation",
        "definition":
            "Emojis, punctuation or formatting "
            "provide relevant pragmatic cues.",
    },
    {
        "category": "insufficient_context",
        "definition":
            "Available information does not establish "
            "whether the reply is sarcastic.",
    },
    {
        "category": "annotation_disagreement",
        "definition":
            "Human annotators disagree and the "
            "reviewer identifies genuine interpretive uncertainty.",
    },
    {
        "category": "other",
        "definition":
            "Another evidence-supported explanation.",
    },
    {
        "category": "undetermined",
        "definition":
            "No defensible explanation can be established.",
    },
])

codebook.to_csv(
    RESULTS_DIR / "error_category_codebook.csv",
    index=False,
)

# ============================================================
# 15. FIGURE: ERROR RATE BY CLASS
# ============================================================

heatmap_data = class_errors.pivot(
    index="model_name",
    columns="class",
    values="error_rate",
)

heatmap_data = heatmap_data.reindex(
    index=[
        MODEL_NAMES[m]
        for m in ANALYSIS_MODELS
    ],
    columns=LABELS,
)

fig, ax = plt.subplots(
    figsize=(9, 6.5)
)

sns.heatmap(
    heatmap_data * 100,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={
        "label": "Error rate (%)"
    },
    ax=ax,
)

ax.set_xlabel("Ground-truth class")
ax.set_ylabel("Model")

ax.set_title(
    "Classification Error Rates by True Class"
)

ax.tick_params(
    axis="x",
    rotation=15,
)

ax.tick_params(
    axis="y",
    rotation=0,
)

save_figure(
    fig,
    "error_rates_by_class.png",
)

# ============================================================
# 16. FIGURE: V1 VS CHATGPT ERROR TYPES
# ============================================================

comparison_errors = error_types.loc[
    error_types["model_id"].isin(
        ["jayden_run1", "chatgpt"]
    )
]

plot_data = comparison_errors.pivot(
    index="error_type",
    columns="model_name",
    values="count",
).fillna(0)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

plot_data.plot(
    kind="barh",
    color=[
        "#CC6677",
        "#4477AA",
    ],
    ax=ax,
)

for container in ax.containers:

    ax.bar_label(
        container,
        padding=3,
        fontsize=9,
    )

ax.set_xlabel("Number of incorrect predictions")
ax.set_ylabel("Actual -> Predicted")

ax.set_title(
    "SarcasmLens V1 vs. ChatGPT: Error Types"
)

ax.legend(
    title="Model",
    frameon=False,
)

ax.spines[
    ["top", "right"]
].set_visible(False)

ax.set_xlim(
    0,
    max(
        1,
        plot_data.to_numpy().max() * 1.2,
    ),
)

save_figure(
    fig,
    "v1_vs_chatgpt_error_types.png",
)

# ============================================================
# 17. FIGURE: PREDICTION COMPLEMENTARITY
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 4.8)
)

bars = ax.barh(
    comparison["outcome"],
    comparison["samples"],
    color=[
        "#228833",
        "#4477AA",
        "#CC6677",
        "#999999",
    ],
)

ax.bar_label(
    bars,
    padding=5,
)

ax.invert_yaxis()

ax.set_xlabel("Number of test samples")

ax.set_title(
    "Prediction Agreement: SarcasmLens V1 and ChatGPT"
)

ax.set_xlim(
    0,
    comparison["samples"].max() * 1.2,
)

ax.spines[
    ["top", "right"]
].set_visible(False)

save_figure(
    fig,
    "v1_vs_chatgpt_complementarity.png",
)

# ============================================================
# 18. FIGURE: HUMAN AGREEMENT VS MODEL ERRORS
# ============================================================

selected_agreement = agreement_errors.loc[
    agreement_errors["model_id"].isin(
        ["jayden_run1", "chatgpt"]
    )
]

agreement_plot = selected_agreement.pivot(
    index="agreement_level",
    columns="model_name",
    values="error_rate",
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

(agreement_plot * 100).plot(
    kind="bar",
    color=[
        "#CC6677",
        "#4477AA",
    ],
    ax=ax,
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        padding=3,
    )

ax.set_xlabel("Human annotation agreement")
ax.set_ylabel("Model error rate (%)")

ax.set_title(
    "Human Agreement and Classification Errors"
)

ax.tick_params(
    axis="x",
    rotation=15,
)

ax.set_ylim(0, 115)

ax.legend(
    title="Model",
    frameon=False,
)

ax.spines[
    ["top", "right"]
].set_visible(False)

save_figure(
    fig,
    "human_agreement_vs_v1_chatgpt.png",
)

# ============================================================
# 19. SAVE AGGREGATE SUMMARY
# ============================================================

summary = {
    "test_samples": len(analysis),

    "competition_models": len(
        COMPETITION_MODELS
    ),

    "nontrivial_models_analyzed": len(
        ANALYSIS_MODELS
    ),

    "majority_baseline_included": True,

    "common_mistake_definition":
        "Incorrectly classified by at least "
        "four of six competition models",

    "common_mistakes": len(
        common_mistakes
    ),

    "all_six_wrong": len(
        all_six_wrong
    ),

    "all_six_correct": int(
        analysis["all_six_correct"].sum()
    ),

    "all_eight_wrong": int(
        (
            analysis["all_eight_models_wrong"] == 8
        ).sum()
    ),

    "selected_model_errors": len(
        selected_model_errors
    ),

    "chatgpt_errors": len(
        chatgpt_errors
    ),

    "chatgpt_false_sarcasm_predictions": len(
        chatgpt_false_sarcasm
    ),

    "sarcastic_test_samples": len(
        sarcastic_samples
    ),

    "v1_correct_sarcastic_samples": int(
        (~sarcastic_samples["jayden_run1_wrong"])
        .sum()
    ),

    "chatgpt_correct_sarcastic_samples": int(
        (~sarcastic_samples["chatgpt_wrong"])
        .sum()
    ),

    "both_correct": len(
        both_correct
    ),

    "only_v1_correct": len(
        selected_model_rescues
    ),

    "only_chatgpt_correct": len(
        chatgpt_rescues
    ),

    "both_wrong": len(
        both_wrong
    ),

    "manual_review_samples": len(
        review
    ),

    "manual_review_status":
        "Requires human interpretation; "
        "review template prepared",

    "dataset_modified": False,

    "models_retrained": False,

    "augmentation_used": False,

    "limitations": [
        "Only two sarcastic test samples",
        "Error categories require manual interpretation",
        "Annotation disagreement does not establish "
        "the cause of a model error",
        "Observed test errors must not be used "
        "to construct targeted training examples "
        "for evaluation on the same test set",
    ],
}

with (
    RESULTS_DIR / "qualitative_summary.json"
).open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False,
    )

# ============================================================
# 20. TERMINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("ERROR ANALYSIS SUMMARY")
print("=" * 75)

print(
    json.dumps(
        summary,
        indent=4,
        ensure_ascii=False,
    )
)

print("\nSarcasmLens V1 error transitions:")

print(
    error_types.loc[
        error_types["model_id"] == "jayden_run1",
        ["actual", "predicted", "count"],
    ].to_string(index=False)
)

print("\nChatGPT error transitions:")

print(
    error_types.loc[
        error_types["model_id"] == "chatgpt",
        ["actual", "predicted", "count"],
    ].to_string(index=False)
)

print("\nResults directory:")
print(RESULTS_DIR)

print("\nFigures directory:")
print(FIGURES_DIR)

print("\nPrivate review directory:")
print(PRIVATE_DIR)

print("\n[PASS] All data sources integrated")
print("[PASS] Ground-truth consistency verified")
print("[PASS] Common mistakes verified")
print("[PASS] Error transitions calculated")
print("[PASS] Human annotation reasons attached")
print("[PASS] Manual review template available")
print("[PASS] Original dataset and models preserved")

print(
    "\nNEXT: Complete the manual qualitative review."
)
