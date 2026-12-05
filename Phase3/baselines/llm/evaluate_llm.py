
"""
SarcasmLens - Phase 3
Full-test ChatGPT zero-shot evaluation.

Validate manual LLM predictions, evaluate performance,
and generate the final combined leaderboard.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
LLM_DIR = ROOT / "baselines" / "llm"
RESPONSE_DIR = LLM_DIR / "responses"

RESULTS_DIR = ROOT / "results" / "llm"
FIGURES_DIR = RESULTS_DIR / "figures"
PRIVATE_DIR = RESULTS_DIR / "private"

COMPETITION_DIR = ROOT / "results" / "competition"
BASELINE_DIR = ROOT / "results" / "baselines"

for directory in [
    RESULTS_DIR,
    FIGURES_DIR,
    PRIVATE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. CONFIGURATION
# ============================================================

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

EXPECTED_BATCHES = 16
EXPECTED_BATCH_SIZE = 10
EXPECTED_SAMPLES = 160

MODEL_ID = "chatgpt_zero_shot_full"

COLORS = [
    "#4477AA",
    "#EEAA33",
    "#CC6677",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

def read_csv(path):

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


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

# ============================================================
# 3. LOAD BATCH MANIFEST
# ============================================================

print("=" * 75)
print("FULL-TEST CHATGPT ZERO-SHOT EVALUATION")
print("=" * 75)

manifest = read_csv(
    LLM_DIR / "batch_manifest.csv"
)

validate_ids(manifest, "Batch manifest")

assert len(manifest) == EXPECTED_SAMPLES

assert set(manifest["batch_number"]) == set(
    range(1, EXPECTED_BATCHES + 1)
)

assert (
    manifest.groupby("batch_number").size()
    == EXPECTED_BATCH_SIZE
).all()

print("\n[PASS] Batch manifest validated")

# ============================================================
# 4. VALIDATE ALL RESPONSE FILES
# ============================================================

print("\nValidating ChatGPT response files...")

expected_files = {
    f"response_{i:02d}.csv"
    for i in range(1, EXPECTED_BATCHES + 1)
}

actual_files = {
    p.name
    for p in RESPONSE_DIR.glob("response_*.csv")
}

if expected_files != actual_files:

    raise ValueError(
        f"Missing files: "
        f"{sorted(expected_files - actual_files)}\n"
        f"Unexpected files: "
        f"{sorted(actual_files - expected_files)}"
    )

responses = []
batch_summaries = []

for batch_number in range(
    1,
    EXPECTED_BATCHES + 1,
):

    filename = (
        f"response_{batch_number:02d}.csv"
    )

    response = read_csv(
        RESPONSE_DIR / filename
    )

    if response.columns.tolist() != [
        "id",
        "ground_truth",
    ]:
        raise ValueError(
            f"{filename}: invalid CSV columns. "
            f"Found {response.columns.tolist()}"
        )

    validate_ids(response, filename)

    if len(response) != EXPECTED_BATCH_SIZE:

        raise ValueError(
            f"{filename}: expected "
            f"{EXPECTED_BATCH_SIZE} predictions, "
            f"received {len(response)}"
        )

    expected_ids = set(
        manifest.loc[
            manifest["batch_number"] == batch_number,
            "id",
        ]
    )

    received_ids = set(response["id"])

    if expected_ids != received_ids:

        raise ValueError(
            f"{filename}: ID mismatch\n"
            f"Missing: "
            f"{sorted(expected_ids - received_ids)}\n"
            f"Unexpected: "
            f"{sorted(received_ids - expected_ids)}"
        )

    if response["ground_truth"].isna().any():

        raise ValueError(
            f"{filename}: missing predictions"
        )

    invalid_labels = (
        set(response["ground_truth"]) - set(LABELS)
    )

    if invalid_labels:

        raise ValueError(
            f"{filename}: invalid labels "
            f"{invalid_labels}"
        )

    counts = (
        response["ground_truth"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    batch_summaries.append({
        "batch_number": batch_number,
        "samples": len(response),
        "non_sarcastic": int(
            counts["non-sarcastic"]
        ),
        "ambiguous": int(
            counts["ambiguous"]
        ),
        "sarcastic": int(
            counts["sarcastic"]
        ),
    })

    responses.append(response)

    print(
        f"[PASS] Batch {batch_number:02d}: "
        f"{len(response)} predictions | "
        f"Non-sarcastic={counts['non-sarcastic']} | "
        f"Ambiguous={counts['ambiguous']} | "
        f"Sarcastic={counts['sarcastic']}"
    )

# ============================================================
# 5. COMBINE PREDICTIONS
# ============================================================

predictions = pd.concat(
    responses,
    ignore_index=True,
)

validate_ids(
    predictions,
    "Combined LLM predictions",
)

assert len(predictions) == EXPECTED_SAMPLES

assert set(predictions["id"]) == set(
    manifest["id"]
)

test = read_csv(DATA_DIR / "test.csv")

validate_ids(test, "Test dataset")

assert len(test) == EXPECTED_SAMPLES

assert set(test["id"]) == set(
    predictions["id"]
)

# Preserve original test order.

submission = test[["id"]].merge(
    predictions,
    on="id",
    how="left",
    validate="one_to_one",
)

assert submission["ground_truth"].notna().all()

submission.to_csv(
    PRIVATE_DIR / "chatgpt_full_submission.csv",
    index=False,
)

pd.DataFrame(batch_summaries).to_csv(
    RESULTS_DIR / "batch_summary.csv",
    index=False,
)

print("\n[PASS] All 160 predictions validated")
print("[PASS] No duplicate or missing IDs")
print("[PASS] All labels are valid")
print("[PASS] Combined submission saved")

prediction_counts = (
    submission["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

print("\nFull prediction distribution:")

print(prediction_counts.to_string())

# ============================================================
# 6. LOAD OFFICIAL GROUND TRUTH
# ============================================================

# Ground truth is loaded only after all predictions
# have been generated and validated.

solution = read_csv(
    DATA_DIR / "solution.csv"
)

validate_ids(solution, "Solution")

assert set(solution["id"]) == set(test["id"])

assert solution["ground_truth"].notna().all()

assert set(solution["ground_truth"]).issubset(
    LABELS
)

usage_column = next(
    (
        column
        for column in solution.columns
        if column.lower() == "usage"
    ),
    None,
)

if usage_column is None:

    raise ValueError(
        "Usage column missing from solution.csv"
    )

solution = solution.rename(
    columns={usage_column: "Usage"}
)

solution["Usage"] = (
    solution["Usage"]
    .astype(str)
    .str.strip()
    .str.lower()
)

assert set(solution["Usage"]) == {
    "public",
    "private",
}

evaluation = solution[
    ["id", "ground_truth", "Usage"]
].merge(
    submission.rename(
        columns={
            "ground_truth": "prediction"
        }
    ),
    on="id",
    validate="one_to_one",
)

evaluation["correct"] = (
    evaluation["ground_truth"]
    == evaluation["prediction"]
)

assert len(evaluation) == EXPECTED_SAMPLES

evaluation.to_csv(
    PRIVATE_DIR / "all_test_predictions.csv",
    index=False,
)

evaluation.loc[
    ~evaluation["correct"]
].to_csv(
    PRIVATE_DIR / "misclassified_samples.csv",
    index=False,
)

# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def calculate_metrics(df, split_name):

    y_true = df["ground_truth"]
    y_pred = df["prediction"]

    return {
        "model_id": MODEL_ID,
        "split": split_name,
        "samples": len(df),
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0,
            )
        ),
    }

# ============================================================
# 8. FULL / PUBLIC / PRIVATE EVALUATION
# ============================================================

splits = {
    "Full": evaluation,
    "Public": evaluation.loc[
        evaluation["Usage"] == "public"
    ],
    "Private": evaluation.loc[
        evaluation["Usage"] == "private"
    ],
}

assert len(splits["Public"]) == 80
assert len(splits["Private"]) == 80

metric_rows = []
class_rows = []

for split_name, df in splits.items():

    metrics = calculate_metrics(
        df,
        split_name,
    )

    metric_rows.append(metrics)

    report = classification_report(
        df["ground_truth"],
        df["prediction"],
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    for label in LABELS:

        class_rows.append({
            "model_id": MODEL_ID,
            "split": split_name,
            "class": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(
                report[label]["support"]
            ),
            "predicted_count": int(
                (df["prediction"] == label).sum()
            ),
        })

    cm = confusion_matrix(
        df["ground_truth"],
        df["prediction"],
        labels=LABELS,
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        RESULTS_DIR
        / f"confusion_matrix_{split_name.lower()}.csv"
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        linewidths=0.5,
        ax=ax,
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Ground-truth label")

    ax.set_title(
        f"ChatGPT Zero-Shot\n"
        f"{split_name} Test Set (n={len(df)})"
    )

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    save_figure(
        fig,
        f"confusion_matrix_{split_name.lower()}.png",
    )

metrics_df = pd.DataFrame(metric_rows)

per_class_df = pd.DataFrame(class_rows)

metrics_df.to_csv(
    RESULTS_DIR / "llm_metrics.csv",
    index=False,
)

per_class_df.to_csv(
    RESULTS_DIR / "llm_per_class_metrics.csv",
    index=False,
)

print("\n" + "=" * 75)
print("CHATGPT EVALUATION RESULTS")
print("=" * 75)

print(
    metrics_df[
        [
            "split",
            "samples",
            "accuracy",
            "macro_f1",
            "weighted_f1",
        ]
    ].to_string(index=False)
)

print("\nFull-test classification report:")

print(
    classification_report(
        evaluation["ground_truth"],
        evaluation["prediction"],
        labels=LABELS,
        digits=4,
        zero_division=0,
    )
)

# ============================================================
# 9. PREDICTION DISTRIBUTION FIGURE
# ============================================================

actual_counts = (
    evaluation["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

predicted_counts = (
    evaluation["prediction"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

distribution = pd.DataFrame({
    "class": LABELS,
    "ground_truth": actual_counts.to_numpy(),
    "predicted": predicted_counts.to_numpy(),
})

distribution.to_csv(
    RESULTS_DIR / "prediction_distribution.csv",
    index=False,
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

x = np.arange(len(LABELS))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    actual_counts,
    width,
    label="Ground truth",
    color="#4477AA",
)

bars2 = ax.bar(
    x + width / 2,
    predicted_counts,
    width,
    label="ChatGPT predictions",
    color="#CC6677",
)

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(LABELS)

ax.set_ylabel("Number of samples")
ax.set_title("Ground Truth vs. ChatGPT Predictions")
ax.legend(frameon=False)

ax.set_ylim(
    0,
    max(
        actual_counts.max(),
        predicted_counts.max(),
    ) * 1.15,
)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "prediction_distribution.png",
)

# ============================================================
# 10. PER-CLASS METRICS FIGURE
# ============================================================

full_class = per_class_df.loc[
    per_class_df["split"] == "Full"
].set_index("class").reindex(LABELS)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

width = 0.24

for i, metric in enumerate(
    ["precision", "recall", "f1"]
):

    bars = ax.bar(
        x + (i - 1) * width,
        full_class[metric],
        width,
        label=metric.upper(),
        color=COLORS[i],
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9,
    )

ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylim(0, 1.15)

ax.set_ylabel("Score")
ax.set_title("ChatGPT Per-Class Performance")
ax.legend(frameon=False)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "per_class_performance.png",
)

# ============================================================
# 11. LOAD EXISTING COMPETITION LEADERBOARD
# ============================================================

competition = pd.read_csv(
    COMPETITION_DIR / "leaderboard.csv"
)

required_columns = [
    "model_id",
    "full_macro_f1",
    "public_macro_f1",
    "private_macro_f1",
    "accuracy",
]

missing_columns = [
    column
    for column in required_columns
    if column not in competition.columns
]

if missing_columns:

    raise ValueError(
        f"Competition leaderboard missing columns: "
        f"{missing_columns}"
    )

leaderboard = competition[
    required_columns
].copy()

assert leaderboard["model_id"].is_unique

assert len(leaderboard) == 7

# ============================================================
# 12. LOAD ORIGINAL PHASE 2A ML BASELINE
# ============================================================

baseline_metrics = pd.read_csv(
    BASELINE_DIR / "baseline_all_metrics.csv"
)

# Identify the original TF-IDF baseline using
# the actual saved model identifiers.

print("\nAvailable baseline model IDs:")

print(
    baseline_metrics["model_id"]
    .drop_duplicates()
    .tolist()
)

model_ids = (
    baseline_metrics["model_id"]
    .astype(str)
    .str.lower()
)

original_mask = (
    model_ids.str.contains("original")
    & model_ids.str.contains(
        "ml|tfidf|logreg",
        regex=True,
    )
    & ~model_ids.str.contains(
        "chatgpt|llm",
        regex=True,
    )
)

original_ml = baseline_metrics.loc[
    original_mask
].copy()

if original_ml.empty:

    raise ValueError(
        "Could not identify the original ML baseline. "
        "Check baseline_all_metrics.csv model IDs."
    )

original_ml["split_normalized"] = (
    original_ml["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

def get_baseline_split(split_name):

    rows = original_ml.loc[
        original_ml["split_normalized"] == split_name
    ]

    if len(rows) != 1:

        raise ValueError(
            f"Expected one original ML result "
            f"for {split_name}, found {len(rows)}"
        )

    return rows.iloc[0]

ml_full = get_baseline_split("full")
ml_public = get_baseline_split("public")
ml_private = get_baseline_split("private")

ml_row = {
    "model_id": "phase2a_tfidf_logreg",
    "full_macro_f1": float(
        ml_full["macro_f1"]
    ),
    "public_macro_f1": float(
        ml_public["macro_f1"]
    ),
    "private_macro_f1": float(
        ml_private["macro_f1"]
    ),
    "accuracy": float(
        ml_full["accuracy"]
    ),
}

# ============================================================
# 13. ADD FULL-TEST CHATGPT RESULTS
# ============================================================

llm_full = metrics_df.loc[
    metrics_df["split"] == "Full"
].iloc[0]

llm_public = metrics_df.loc[
    metrics_df["split"] == "Public"
].iloc[0]

llm_private = metrics_df.loc[
    metrics_df["split"] == "Private"
].iloc[0]

llm_row = {
    "model_id": MODEL_ID,
    "full_macro_f1": float(
        llm_full["macro_f1"]
    ),
    "public_macro_f1": float(
        llm_public["macro_f1"]
    ),
    "private_macro_f1": float(
        llm_private["macro_f1"]
    ),
    "accuracy": float(
        llm_full["accuracy"]
    ),
}

leaderboard = pd.concat(
    [
        leaderboard,
        pd.DataFrame([ml_row, llm_row]),
    ],
    ignore_index=True,
)

assert len(leaderboard) == 9

assert leaderboard["model_id"].is_unique

leaderboard = leaderboard.sort_values(
    "full_macro_f1",
    ascending=False,
).reset_index(drop=True)

leaderboard.insert(
    0,
    "rank",
    leaderboard["full_macro_f1"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int),
)

# ============================================================
# 14. ADD APPROACH DESCRIPTIONS
# ============================================================

MODEL_NAMES = {
    "jayden_run1": "Jayden - Run 1",
    "jayden_run2": "Jayden - Run 2",
    "jayden_run3": "Jayden - Run 3",
    "abdulhakim_run1": "Abdulhakim - Run 1",
    "belhassen_run1": "Belhassen - Run 1",
    "belhassen_run3": "Belhassen - Run 3",
    "majority_baseline": "Majority baseline",
    "phase2a_tfidf_logreg": "Phase 2a ML baseline",
    MODEL_ID: "ChatGPT zero-shot (160)",
}

APPROACHES = {
    "jayden_run1":
        "Reply-only word/character TF-IDF + LR",

    "jayden_run2":
        "Context and metadata TF-IDF + LR",

    "jayden_run3":
        "Context features + SVD + MLP",

    "abdulhakim_run1":
        "Reply TF-IDF + weighted LR probabilities",

    "belhassen_run1":
        "Multilingual BERT embeddings + MLP",

    "belhassen_run3":
        "Context/reply character TF-IDF + LR",

    "majority_baseline":
        "Most frequent training label",

    "phase2a_tfidf_logreg":
        "Context/reply character TF-IDF + LR",

    MODEL_ID:
        "Manual zero-shot ChatGPT classification",
}

leaderboard["model_name"] = (
    leaderboard["model_id"].map(MODEL_NAMES)
)

leaderboard["approach"] = (
    leaderboard["model_id"].map(APPROACHES)
)

assert leaderboard["model_name"].notna().all()
assert leaderboard["approach"].notna().all()

leaderboard["evaluation_samples"] = 160

leaderboard.to_csv(
    RESULTS_DIR / "final_leaderboard.csv",
    index=False,
)

print("\n" + "=" * 75)
print("FINAL FULL-TEST LEADERBOARD")
print("=" * 75)

print(
    leaderboard[
        [
            "rank",
            "model_name",
            "full_macro_f1",
            "public_macro_f1",
            "private_macro_f1",
            "accuracy",
        ]
    ].to_string(index=False)
)

# ============================================================
# 15. FINAL LEADERBOARD FIGURE
# ============================================================

plot_df = leaderboard.sort_values(
    "full_macro_f1",
    ascending=True,
)

bar_colors = []

for model_id in plot_df["model_id"]:

    if model_id == MODEL_ID:

        bar_colors.append("#CC6677")

    elif model_id == "phase2a_tfidf_logreg":

        bar_colors.append("#228833")

    elif model_id == "majority_baseline":

        bar_colors.append("#999999")

    else:

        bar_colors.append("#4477AA")

fig, ax = plt.subplots(
    figsize=(11, 7)
)

bars = ax.barh(
    plot_df["model_name"],
    plot_df["full_macro_f1"],
    color=bar_colors,
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5,
    fontsize=10,
)

ax.set_xlabel("Macro-F1")

ax.set_title(
    "SarcasmLens: Full-Test Model Comparison\n"
    "160 samples | Three classification labels"
)

ax.set_xlim(
    0,
    max(
        0.55,
        leaderboard["full_macro_f1"].max() + 0.08,
    ),
)

ax.spines[["top", "right"]].set_visible(False)

ax.grid(
    axis="x",
    alpha=0.2,
)

ax.set_axisbelow(True)

save_figure(
    fig,
    "final_leaderboard.png",
)

# ============================================================
# 16. ORIGINAL PHASE 2A LLM SUBSET COMPARISON
# ============================================================

original_llm = read_csv(
    ROOT
    / "baselines"
    / "original"
    / "chatgpt_zero_shot_50_predictions.csv"
)

validate_ids(
    original_llm,
    "Original Phase 2a LLM predictions",
)

assert len(original_llm) == 50

assert set(original_llm["id"]).issubset(
    set(evaluation["id"])
)

assert original_llm["ground_truth"].notna().all()

assert set(
    original_llm["ground_truth"]
).issubset(LABELS)

matched = evaluation.loc[
    evaluation["id"].isin(original_llm["id"])
].copy()

assert len(matched) == 50

old_predictions = matched[
    ["id", "ground_truth", "Usage"]
].merge(
    original_llm.rename(
        columns={
            "ground_truth": "prediction"
        }
    ),
    on="id",
    validate="one_to_one",
)

old_metrics = calculate_metrics(
    old_predictions,
    "Matched 50",
)

old_metrics["model_id"] = (
    "phase2a_chatgpt_zero_shot_50"
)

new_metrics = calculate_metrics(
    matched,
    "Matched 50",
)

matched_comparison = pd.DataFrame([
    old_metrics,
    new_metrics,
])

matched_comparison.to_csv(
    RESULTS_DIR / "matched_50_llm_comparison.csv",
    index=False,
)

print("\nMatched 50-sample LLM comparison:")

print(
    matched_comparison[
        [
            "model_id",
            "samples",
            "accuracy",
            "macro_f1",
        ]
    ].to_string(index=False)
)

# ============================================================
# 17. SAVE EXPERIMENT SUMMARY
# ============================================================

llm_rank = int(
    leaderboard.loc[
        leaderboard["model_id"] == MODEL_ID,
        "rank",
    ].iloc[0]
)

best = leaderboard.iloc[0]

summary = {
    "experiment":
        "Phase 3 full-test zero-shot ChatGPT",

    "evaluation_samples": EXPECTED_SAMPLES,

    "batches": EXPECTED_BATCHES,

    "batch_size": EXPECTED_BATCH_SIZE,

    "all_predictions_validated": True,

    "paid_api_used": False,

    "full_macro_f1": float(
        llm_full["macro_f1"]
    ),

    "full_accuracy": float(
        llm_full["accuracy"]
    ),

    "public_macro_f1": float(
        llm_public["macro_f1"]
    ),

    "private_macro_f1": float(
        llm_private["macro_f1"]
    ),

    "correct_predictions": int(
        llm_full["correct_predictions"]
    ),

    "incorrect_predictions": int(
        EXPECTED_SAMPLES
        - llm_full["correct_predictions"]
    ),

    "prediction_distribution": {
        label: int(prediction_counts[label])
        for label in LABELS
    },

    "llm_rank": llm_rank,

    "total_compared_approaches": len(
        leaderboard
    ),

    "best_full_test_model": str(
        best["model_id"]
    ),

    "best_full_test_macro_f1": float(
        best["full_macro_f1"]
    ),

    "original_phase2a_llm_macro_f1": float(
        old_metrics["macro_f1"]
    ),

    "phase3_llm_matched_50_macro_f1": float(
        new_metrics["macro_f1"]
    ),

    "original_phase2a_llm_preserved": True,

    "competition_predictions":
        "Reproduced from participant notebooks",

    "llm_latency":
        "Not measured under controlled conditions",

    "reproducibility_limitation":
        "Manual ChatGPT interface; exact model "
        "snapshot and deterministic inference "
        "are not guaranteed.",
}

with (
    RESULTS_DIR / "llm_summary.json"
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
# 18. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("LLM EVALUATION COMPLETED")
print("=" * 75)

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

print("\nPrivate predictions directory:")
print(PRIVATE_DIR)

print("\n[PASS] Full-test LLM evaluation completed")
print("[PASS] Nine approaches compared")
print("[PASS] Original Phase 2a LLM preserved")
print("[PASS] Final leaderboard generated")
