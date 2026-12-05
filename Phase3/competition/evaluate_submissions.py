
"""
SarcasmLens - Phase 3
Competition Evaluation

Evaluates all six reproduced competition runs
and the majority-class baseline.

Primary metric: Macro-F1
Evaluation: Full test, public, and private splits.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

PREDICTIONS_DIR = (
    ROOT / "competition" / "reproduced"
)

RESULTS_DIR = ROOT / "results" / "competition"

FIGURES_DIR = RESULTS_DIR / "figures"

ERROR_DIR = RESULTS_DIR / "errors"

for directory in [
    RESULTS_DIR,
    FIGURES_DIR,
    ERROR_DIR,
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

RUNS = [
    {
        "participant": "Jayden Farrell",
        "run": "Run 1",
        "model_id": "jayden_run1",
        "approach": "Reply word/char TF-IDF + LR",
        "file": "jayden_run1_submission.csv",
    },
    {
        "participant": "Jayden Farrell",
        "run": "Run 2",
        "model_id": "jayden_run2",
        "approach": "Context and metadata TF-IDF + LR",
        "file": "jayden_run2_submission.csv",
    },
    {
        "participant": "Jayden Farrell",
        "run": "Run 3",
        "model_id": "jayden_run3",
        "approach": "Context TF-IDF + SVD + MLP",
        "file": "jayden_run3_submission.csv",
    },
    {
        "participant": "Abdulhakim Abayu",
        "run": "Run 1",
        "model_id": "abdulhakim_run1",
        "approach": "Reply TF-IDF + LR + probability adjustment",
        "file": "abdulhakim_run1_submission.csv",
    },
    {
        "participant": "Belhassen Khefacha",
        "run": "Run 1",
        "model_id": "belhassen_run1",
        "approach": "Multilingual BERT CLS + MLP",
        "file": "belhassen_run1_submission.csv",
    },
    {
        "participant": "Belhassen Khefacha",
        "run": "Run 3",
        "model_id": "belhassen_run3",
        "approach": "Context character TF-IDF + LR",
        "file": "belhassen_run3_submission.csv",
    },
]


# ============================================================
# 3. HELPER FUNCTIONS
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


# ============================================================
# 4. LOAD AND VALIDATE GROUND TRUTH
# ============================================================

section("LOADING GROUND TRUTH")

train = read_csv(DATA_DIR / "train.csv")

test = read_csv(DATA_DIR / "test.csv")

solution = read_csv(DATA_DIR / "solution.csv")

sample = read_csv(
    DATA_DIR / "sample_submission.csv"
)

for name, df in [
    ("Train", train),
    ("Test", test),
    ("Solution", solution),
    ("Sample submission", sample),
]:

    if df["id"].isna().any():
        raise ValueError(
            f"{name}: missing IDs"
        )

    if not df["id"].is_unique:
        raise ValueError(
            f"{name}: duplicate IDs"
        )

if set(test["id"]) != set(solution["id"]):

    raise ValueError(
        "Test and solution IDs do not match"
    )

if set(test["id"]) != set(sample["id"]):

    raise ValueError(
        "Test and sample submission IDs do not match"
    )

if not set(train["id"]).isdisjoint(
    set(test["id"])
):

    raise ValueError(
        "Train and test IDs overlap"
    )

if solution["ground_truth"].isna().any():

    raise ValueError(
        "Missing ground-truth labels"
    )

if not set(solution["ground_truth"]) <= set(LABELS):

    raise ValueError(
        "Invalid ground-truth labels"
    )

ground_truth = test.merge(
    solution,
    on="id",
    how="left",
    validate="one_to_one",
)

ground_truth["Usage"] = (
    ground_truth["Usage"]
    .astype(str)
    .str.strip()
    .str.lower()
)

if set(ground_truth["Usage"]) != {
    "public",
    "private",
}:

    raise ValueError(
        "Unexpected Kaggle Usage values"
    )

assert len(ground_truth) == 160

print("Full test samples:", len(ground_truth))

print("\nKaggle split distribution:")

print(
    ground_truth["Usage"].value_counts()
)

print("\nGround-truth distribution:")

print(
    ground_truth["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)


# ============================================================
# 5. LOAD AND ALIGN SUBMISSIONS
# ============================================================

section("VALIDATING REPRODUCED SUBMISSIONS")

predictions = {}

for run in RUNS:

    path = PREDICTIONS_DIR / run["file"]

    if not path.exists():

        raise FileNotFoundError(
            f"Missing submission: {path}"
        )

    submission = read_csv(path)

    required = {
        "id",
        "ground_truth",
    }

    if not required <= set(submission.columns):

        raise ValueError(
            f"{path.name}: invalid schema"
        )

    if submission["id"].isna().any():

        raise ValueError(
            f"{path.name}: missing IDs"
        )

    if not submission["id"].is_unique:

        raise ValueError(
            f"{path.name}: duplicate IDs"
        )

    if set(submission["id"]) != set(
        ground_truth["id"]
    ):

        raise ValueError(
            f"{path.name}: incorrect IDs"
        )

    if submission["ground_truth"].isna().any():

        raise ValueError(
            f"{path.name}: missing predictions"
        )

    invalid = (
        set(submission["ground_truth"])
        - set(LABELS)
    )

    if invalid:

        raise ValueError(
            f"{path.name}: invalid labels {invalid}"
        )

    aligned = (
        ground_truth[["id"]]
        .merge(
            submission[
                ["id", "ground_truth"]
            ],
            on="id",
            how="left",
            validate="one_to_one",
        )
    )

    predictions[run["model_id"]] = (
        aligned["ground_truth"].to_numpy()
    )

    print(
        f"[PASS] {run['model_id']}: "
        f"{len(aligned)} predictions"
    )


# ============================================================
# 6. MAJORITY BASELINE
# ============================================================

majority_label = (
    train["ground_truth"]
    .value_counts()
    .idxmax()
)

baseline_id = "majority_baseline"

predictions[baseline_id] = np.repeat(
    majority_label,
    len(ground_truth),
)

BASELINE = {
    "participant": "Baseline",
    "run": "Majority",
    "model_id": baseline_id,
    "approach": "Always predict majority class",
}

ALL_RUNS = RUNS + [BASELINE]

print(
    "\nMajority baseline label:",
    majority_label,
)


# ============================================================
# 7. EVALUATION FUNCTIONS
# ============================================================

def calculate_metrics(y_true, y_pred):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0,
        )
    )

    metrics = {
        "samples": int(len(y_true)),
        "correct_predictions": int(
            np.sum(y_true == y_pred)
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
            np.mean(precision)
        ),
        "macro_recall": float(
            np.mean(recall)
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

    per_class = []

    for i, label in enumerate(LABELS):

        per_class.append({
            "class": label,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "predicted_count": int(
                np.sum(y_pred == label)
            ),
        })

    return metrics, per_class


# ============================================================
# 8. EVALUATE FULL / PUBLIC / PRIVATE
# ============================================================

section("EVALUATING ALL COMPETITION RUNS")

y_true = (
    ground_truth["ground_truth"]
    .to_numpy()
)

masks = {
    "Full": np.ones(
        len(ground_truth),
        dtype=bool,
    ),
    "Public": (
        ground_truth["Usage"]
        .eq("public")
        .to_numpy()
    ),
    "Private": (
        ground_truth["Usage"]
        .eq("private")
        .to_numpy()
    ),
}

metric_rows = []

class_rows = []

leaderboard_rows = []

for run in ALL_RUNS:

    model_id = run["model_id"]

    y_pred = predictions[model_id]

    metadata = {
        "participant": run["participant"],
        "run": run["run"],
        "model_id": model_id,
        "approach": run["approach"],
        "prediction_source": (
            "computed_baseline"
            if model_id == baseline_id
            else "reproduced"
        ),
    }

    leaderboard_row = metadata.copy()

    for split_name, mask in masks.items():

        metrics, per_class = calculate_metrics(
            y_true[mask],
            y_pred[mask],
        )

        metric_rows.append({
            **metadata,
            "split": split_name,
            **metrics,
        })

        for row in per_class:

            class_rows.append({
                **metadata,
                "split": split_name,
                **row,
            })

        leaderboard_row[
            f"{split_name.lower()}_macro_f1"
        ] = metrics["macro_f1"]

        if split_name == "Full":

            leaderboard_row.update({
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": (
                    metrics["balanced_accuracy"]
                ),
                "weighted_f1": (
                    metrics["weighted_f1"]
                ),
                "correct_predictions": (
                    metrics["correct_predictions"]
                ),
            })

    leaderboard_rows.append(
        leaderboard_row
    )

    print(
        f"{model_id:25s} | "
        f"Full Macro-F1: "
        f"{leaderboard_row['full_macro_f1']:.6f}"
    )


# ============================================================
# 9. SAVE METRICS AND LEADERBOARD
# ============================================================

leaderboard = pd.DataFrame(
    leaderboard_rows
)

leaderboard = leaderboard.sort_values(
    "full_macro_f1",
    ascending=False,
).reset_index(drop=True)

leaderboard.insert(
    0,
    "rank",
    leaderboard["full_macro_f1"]
    .rank(
        method="min",
        ascending=False,
    )
    .astype(int),
)

leaderboard.to_csv(
    RESULTS_DIR / "leaderboard.csv",
    index=False,
)

metrics_df = pd.DataFrame(metric_rows)

metrics_df.to_csv(
    RESULTS_DIR / "all_metrics.csv",
    index=False,
)

per_class_df = pd.DataFrame(class_rows)

per_class_df.to_csv(
    RESULTS_DIR / "per_class_metrics.csv",
    index=False,
)

section("FULL-TEST LEADERBOARD")

display_columns = [
    "rank",
    "model_id",
    "full_macro_f1",
    "public_macro_f1",
    "private_macro_f1",
    "accuracy",
]

print(
    leaderboard[display_columns]
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 10. COMPARE BEST REPRODUCED KAGGLE SCORES
# ============================================================

section("KAGGLE LEADERBOARD VERIFICATION")

# Previously recorded participant-level
# best leaderboard scores.
#
# These are not individual run-level scores.

kaggle_reference = {
    "Jayden Farrell": {
        "public": 0.422811,
        "private": 0.466722,
    },
    "Abdulhakim Abayu": {
        "public": 0.396994,
        "private": 0.396994,
    },
    "Belhassen Khefacha": {
        "public": 0.418932,
        "private": 0.364931,
    },
}

verification_rows = []

for participant, reference in (
    kaggle_reference.items()
):

    subset = leaderboard[
        leaderboard["participant"] == participant
    ]

    for split in ["public", "private"]:

        score_column = f"{split}_macro_f1"

        best_index = (
            subset[score_column].idxmax()
        )

        best_row = subset.loc[best_index]

        reproduced = float(
            best_row[score_column]
        )

        original = reference[split]

        difference = abs(
            reproduced - original
        )

        verification_rows.append({
            "participant": participant,
            "split": split,
            "best_reproduced_run": (
                best_row["run"]
            ),
            "original_best_score": original,
            "reproduced_best_score": reproduced,
            "absolute_difference": difference,
            "matches_reported_precision": bool(
                round(reproduced, 6)
                == round(original, 6)
            ),
        })

verification = pd.DataFrame(
    verification_rows
)

verification.to_csv(
    RESULTS_DIR / "kaggle_verification.csv",
    index=False,
)

print(
    verification.round(6)
    .to_string(index=False)
)


# ============================================================
# 11. CONFUSION MATRICES
# ============================================================

section("GENERATING CONFUSION MATRICES")

for run in ALL_RUNS:

    model_id = run["model_id"]

    y_pred = predictions[model_id]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        RESULTS_DIR
        / f"{model_id}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 5.5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=DISPLAY_LABELS,
        yticklabels=DISPLAY_LABELS,
        cbar=False,
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title(
        f"{run['participant']} - {run['run']}"
    )

    ax.set_xlabel("Predicted class")

    ax.set_ylabel("True class")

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
        f"{model_id}_confusion_matrix.png",
    )


# ============================================================
# 12. FULL-TEST LEADERBOARD FIGURE
# ============================================================

section("GENERATING LEADERBOARD FIGURES")

plot_data = leaderboard.copy()

plot_data["display_name"] = (
    plot_data["participant"]
    .str.split()
    .str[0]
    + " - "
    + plot_data["run"]
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

colors = [
    "#9CA3AF"
    if model_id == baseline_id
    else "#4676C4"
    for model_id in plot_data["model_id"]
]

bars = ax.barh(
    plot_data["display_name"],
    plot_data["full_macro_f1"],
    color=colors,
)

ax.invert_yaxis()

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5,
)

ax.set_xlim(0, 1)

ax.set_xlabel("Macro-F1")

ax.set_title(
    "Competition Leaderboard - Full Test Set"
)

save_figure(
    fig,
    "full_test_leaderboard.png",
)


# ============================================================
# 13. PUBLIC / PRIVATE / FULL COMPARISON
# ============================================================

split_plot = plot_data.melt(
    id_vars=["display_name"],
    value_vars=[
        "full_macro_f1",
        "public_macro_f1",
        "private_macro_f1",
    ],
    var_name="split",
    value_name="macro_f1",
)

split_plot["split"] = (
    split_plot["split"]
    .map({
        "full_macro_f1": "Full",
        "public_macro_f1": "Public",
        "private_macro_f1": "Private",
    })
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

sns.barplot(
    data=split_plot,
    y="display_name",
    x="macro_f1",
    hue="split",
    hue_order=[
        "Full",
        "Public",
        "Private",
    ],
    palette=[
        "#27866B",
        "#4676C4",
        "#E6A23C",
    ],
    ax=ax,
)

ax.set_xlim(0, 1)

ax.set_xlabel("Macro-F1")

ax.set_ylabel("")

ax.set_title(
    "Full, Public and Private Test Performance"
)

ax.legend(title="Test split")

save_figure(
    fig,
    "split_comparison.png",
)


# ============================================================
# 14. PER-CLASS F1 COMPARISON
# ============================================================

full_class = per_class_df[
    per_class_df["split"] == "Full"
].copy()

class_matrix = full_class.pivot(
    index="model_id",
    columns="class",
    values="f1",
)

class_matrix = class_matrix.reindex(
    index=leaderboard["model_id"],
    columns=LABELS,
)

fig, ax = plt.subplots(
    figsize=(8.5, 6)
)

sns.heatmap(
    class_matrix,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=DISPLAY_LABELS,
    linewidths=0.5,
    ax=ax,
)

ax.set_title(
    "Per-Class F1 Score - Full Test Set"
)

ax.set_xlabel("Sarcasm class")

ax.set_ylabel("Model")

save_figure(
    fig,
    "per_class_f1_comparison.png",
)


# ============================================================
# 15. PREDICTION DISTRIBUTION
# ============================================================

distribution_rows = []

for run in ALL_RUNS:

    model_id = run["model_id"]

    for label in LABELS:

        distribution_rows.append({
            "model_id": model_id,
            "class": label,
            "count": int(
                np.sum(
                    predictions[model_id] == label
                )
            ),
        })

for label in LABELS:

    distribution_rows.append({
        "model_id": "ground_truth",
        "class": label,
        "count": int(
            np.sum(y_true == label)
        ),
    })

distribution = pd.DataFrame(
    distribution_rows
)

distribution.to_csv(
    RESULTS_DIR
    / "prediction_distribution.csv",
    index=False,
)

distribution_matrix = (
    distribution.pivot(
        index="model_id",
        columns="class",
        values="count",
    )
    .reindex(columns=LABELS)
)

order = (
    leaderboard["model_id"].tolist()
    + ["ground_truth"]
)

distribution_matrix = (
    distribution_matrix.reindex(order)
)

ax = distribution_matrix.plot(
    kind="barh",
    stacked=True,
    figsize=(11, 7),
    color=[
        "#4676C4",
        "#E6A23C",
        "#D9534F",
    ],
)

ax.invert_yaxis()

ax.set_xlabel("Number of samples")

ax.set_ylabel("")

ax.set_title(
    "Predicted Class Distribution"
)

ax.legend(
    title="Class",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.1),
    ncol=3,
)

save_figure(
    ax.get_figure(),
    "prediction_distribution.png",
)


# ============================================================
# 16. INDIVIDUAL MODEL ERRORS
# ============================================================

section("ANALYZING MODEL ERRORS")

# Store IDs and labels only.
# Raw social-media text remains in the dataset.

errors = ground_truth[
    ["id", "platform", "Usage", "ground_truth"]
].copy()

wrong_columns = []

for run in ALL_RUNS:

    model_id = run["model_id"]

    errors[f"{model_id}_prediction"] = (
        predictions[model_id]
    )

    wrong_column = f"{model_id}_wrong"

    errors[wrong_column] = (
        predictions[model_id] != y_true
    ).astype(int)

    if model_id != baseline_id:

        wrong_columns.append(
            wrong_column
        )

    individual = errors.loc[
        errors[wrong_column] == 1,
        [
            "id",
            "platform",
            "Usage",
            "ground_truth",
            f"{model_id}_prediction",
        ],
    ].copy()

    individual = individual.rename(
        columns={
            f"{model_id}_prediction":
                "prediction"
        }
    )

    individual.to_csv(
        ERROR_DIR
        / f"{model_id}_errors.csv",
        index=False,
    )

    print(
        f"{model_id}: "
        f"{len(individual)} incorrect predictions"
    )


# ============================================================
# 17. COMMON MISTAKES
# ============================================================

# Only the six competition runs are counted.
# The majority baseline is excluded.

n_models = len(RUNS)

errors["models_wrong"] = (
    errors[wrong_columns].sum(axis=1)
)

errors["models_correct"] = (
    n_models - errors["models_wrong"]
)

errors["error_rate"] = (
    errors["models_wrong"] / n_models
)

errors = errors.sort_values(
    ["models_wrong", "id"],
    ascending=[False, True],
)

errors.to_csv(
    ERROR_DIR / "all_test_predictions.csv",
    index=False,
)

# Strict majority: at least 4 of 6 models.

majority_threshold = n_models // 2 + 1

common_errors = errors[
    errors["models_wrong"]
    >= majority_threshold
]

common_errors.to_csv(
    ERROR_DIR / "common_mistakes.csv",
    index=False,
)

all_wrong = errors[
    errors["models_wrong"] == n_models
]

all_wrong.to_csv(
    ERROR_DIR / "all_models_wrong.csv",
    index=False,
)

all_correct = errors[
    errors["models_wrong"] == 0
]

all_correct.to_csv(
    ERROR_DIR / "all_models_correct.csv",
    index=False,
)

error_by_class = (
    errors.groupby("ground_truth")
    .agg(
        samples=("id", "count"),
        mean_models_wrong=(
            "models_wrong",
            "mean",
        ),
        mean_error_rate=(
            "error_rate",
            "mean",
        ),
        all_models_wrong=(
            "models_wrong",
            lambda x: int(
                (x == n_models).sum()
            ),
        ),
        majority_models_wrong=(
            "models_wrong",
            lambda x: int(
                (x >= majority_threshold).sum()
            ),
        ),
    )
    .reset_index()
)

error_by_class.to_csv(
    ERROR_DIR / "error_summary_by_class.csv",
    index=False,
)

print("\nCommon mistake summary:")

print(
    "Wrong by majority of models:",
    len(common_errors),
)

print(
    "Wrong by all six models:",
    len(all_wrong),
)

print(
    "Correct by all six models:",
    len(all_correct),
)

print("\nError summary by class:")

print(
    error_by_class.round(4)
    .to_string(index=False)
)


# ============================================================
# 18. COMMON MISTAKE FIGURE
# ============================================================

difficulty = (
    errors["models_wrong"]
    .value_counts()
    .reindex(
        range(n_models + 1),
        fill_value=0,
    )
    .sort_index()
)

fig, ax = plt.subplots(
    figsize=(8.5, 5)
)

bars = ax.bar(
    difficulty.index,
    difficulty.values,
    color=[
        "#27866B"
        if i == 0
        else "#D9534F"
        if i >= majority_threshold
        else "#4676C4"
        for i in difficulty.index
    ],
)

ax.bar_label(
    bars,
    padding=4,
)

ax.set_xticks(
    range(n_models + 1)
)

ax.set_xlabel(
    "Number of models predicting incorrectly"
)

ax.set_ylabel("Number of test samples")

ax.set_title(
    "Common Mistakes Across Competition Models"
)

ax.margins(y=0.15)

save_figure(
    fig,
    "common_mistakes.png",
)


# ============================================================
# 19. SAVE EVALUATION SUMMARY
# ============================================================

competition_only = leaderboard[
    leaderboard["model_id"] != baseline_id
]

best = competition_only.iloc[0]

summary = {
    "competition_runs": len(RUNS),
    "baselines_evaluated": 1,
    "test_samples": len(ground_truth),
    "public_samples": int(
        masks["Public"].sum()
    ),
    "private_samples": int(
        masks["Private"].sum()
    ),
    "primary_metric": "macro_f1",
    "best_reproduced_competition_model": {
        "participant": best["participant"],
        "run": best["run"],
        "model_id": best["model_id"],
        "approach": best["approach"],
        "full_macro_f1": float(
            best["full_macro_f1"]
        ),
        "accuracy": float(
            best["accuracy"]
        ),
    },
    "majority_baseline_macro_f1": float(
        leaderboard.loc[
            leaderboard["model_id"]
            == baseline_id,
            "full_macro_f1",
        ].iloc[0]
    ),
    "common_mistakes": int(
        len(common_errors)
    ),
    "all_models_wrong": int(
        len(all_wrong)
    ),
    "all_models_correct": int(
        len(all_correct)
    ),
    "common_mistake_threshold": (
        majority_threshold
    ),
    "prediction_source": (
        "Reproduced competition implementations"
    ),
    "evaluation_status": (
        "Competition runs evaluated; "
        "Phase 2a ML and LLM baselines pending"
    ),
}

with (
    RESULTS_DIR / "evaluation_summary.json"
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
# 20. FINAL REPORT
# ============================================================

section("COMPETITION EVALUATION COMPLETED")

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

print("\nError analysis directory:")
print(ERROR_DIR)

print(
    "\nAll competition runs evaluated successfully."
)
