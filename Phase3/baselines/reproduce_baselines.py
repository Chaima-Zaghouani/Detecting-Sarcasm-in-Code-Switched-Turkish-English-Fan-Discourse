
"""
SarcasmLens - Phase 3
Original Phase 2a Baseline Reproduction and Evaluation
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import joblib
import sklearn

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ORIGINAL_DIR = ROOT / "baselines" / "original"
REPRODUCED_DIR = ROOT / "baselines" / "reproduced"

RESULTS_DIR = ROOT / "results" / "baselines"
FIGURES_DIR = RESULTS_DIR / "figures"
PRIVATE_DIR = RESULTS_DIR / "private"
MODELS_DIR = ROOT / "models"

for directory in [
    REPRODUCED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    PRIVATE_DIR,
    MODELS_DIR,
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

DISPLAY_LABELS = [
    "Non-sarcastic",
    "Ambiguous",
    "Sarcastic",
]

SEED = 42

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
# 3. HELPER FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={"id": str},
    )


def validate_ids(df, name):

    if "id" not in df.columns:
        raise ValueError(f"{name}: missing ID column")

    if df["id"].isna().any():
        raise ValueError(f"{name}: missing IDs")

    if not df["id"].is_unique:
        raise ValueError(f"{name}: duplicate IDs")


def validate_labels(df, name):

    if "ground_truth" not in df.columns:
        raise ValueError(f"{name}: missing label column")

    if df["ground_truth"].isna().any():
        raise ValueError(f"{name}: missing labels")

    invalid = set(df["ground_truth"]) - set(LABELS)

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

    print("Saved figure:", filename)


# Exact text formatting from Phase 2a.
def prepare_text(df):

    parent = df["parent_comment"].fillna("").astype(str)
    reply = df["reply"].fillna("").astype(str)

    return (
        "CONTEXT: " + parent +
        " REPLY: " + reply
    )


# ============================================================
# 4. LOAD TRAINING AND TEST DATA
# ============================================================

section("LOADING DATASET")

train = read_csv(DATA_DIR / "train.csv")
test = read_csv(DATA_DIR / "test.csv")

sample = read_csv(
    DATA_DIR / "sample_submission.csv"
)

for name, df in [
    ("Training data", train),
    ("Testing data", test),
    ("Sample submission", sample),
]:
    validate_ids(df, name)

validate_labels(train, "Training data")

assert len(train) == 640
assert len(test) == 160

assert set(train["id"]).isdisjoint(
    set(test["id"])
)

assert set(test["id"]) == set(sample["id"])

print("Training samples:", len(train))
print("Testing samples:", len(test))

print("\nTraining class distribution:")

print(
    train["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

X_train = prepare_text(train)
y_train = train["ground_truth"]

X_test = prepare_text(test)

# ============================================================
# 5. ORIGINAL PHASE 2a ML MODEL
# ============================================================

section("ORIGINAL TF-IDF + LOGISTIC REGRESSION")

# Original Phase 2a configuration.
# No hyperparameter modifications.

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=30000,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
        ),
    ),
])

print(model)

# ============================================================
# 6. ORIGINAL THREE-FOLD CROSS-VALIDATION
# ============================================================

section("THREE-FOLD CROSS-VALIDATION")

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED,
)

start = time.perf_counter()

cv_predictions = cross_val_predict(
    model,
    X_train,
    y_train,
    cv=cv,
    n_jobs=1,
)

cv_time = time.perf_counter() - start

cv_macro_f1 = f1_score(
    y_train,
    cv_predictions,
    average="macro",
    labels=LABELS,
    zero_division=0,
)

cv_accuracy = accuracy_score(
    y_train,
    cv_predictions,
)

print(f"CV Macro-F1: {cv_macro_f1:.6f}")
print(f"CV Accuracy: {cv_accuracy:.6f}")
print(f"CV time: {cv_time:.3f} seconds")

print("\nClassification report:")

print(
    classification_report(
        y_train,
        cv_predictions,
        labels=LABELS,
        zero_division=0,
    )
)

cv_report = classification_report(
    y_train,
    cv_predictions,
    labels=LABELS,
    zero_division=0,
    output_dict=True,
)

pd.DataFrame(cv_report).T.to_csv(
    RESULTS_DIR / "ml_cv_classification_report.csv"
)

cv_cm = confusion_matrix(
    y_train,
    cv_predictions,
    labels=LABELS,
)

pd.DataFrame(
    cv_cm,
    index=LABELS,
    columns=LABELS,
).to_csv(
    RESULTS_DIR / "ml_cv_confusion_matrix.csv"
)

# ============================================================
# 7. TRAIN FINAL ML BASELINE
# ============================================================

section("TRAINING FINAL ML BASELINE")

start = time.perf_counter()

model.fit(
    X_train,
    y_train,
)

training_time = time.perf_counter() - start

print(f"Training time: {training_time:.3f} seconds")

print(
    "Vocabulary size:",
    len(model.named_steps["tfidf"].vocabulary_),
)

# ============================================================
# 8. GENERATE REPRODUCED TEST PREDICTIONS
# ============================================================

section("GENERATING TEST PREDICTIONS")

test_predictions = model.predict(X_test)

reproduced = pd.DataFrame({
    "id": test["id"],
    "ground_truth": test_predictions,
})

validate_ids(reproduced, "Reproduced predictions")
validate_labels(reproduced, "Reproduced predictions")

reproduced.to_csv(
    REPRODUCED_DIR / "baseline_tfidf_logreg.csv",
    index=False,
)

print("Reproduced predictions:", len(reproduced))

print(
    reproduced["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

# ============================================================
# 9. SAVE TRAINED MODEL
# ============================================================

section("SAVING TRAINED MODEL")

model_path = MODELS_DIR / "phase2a_tfidf_logreg.joblib"

joblib.dump(
    model,
    model_path,
    compress=3,
)

model_size_mb = (
    model_path.stat().st_size / (1024 ** 2)
)

# Confirm that the saved model can be loaded.
loaded_model = joblib.load(model_path)

loaded_predictions = loaded_model.predict(X_test)

assert np.array_equal(
    loaded_predictions,
    test_predictions,
)

print("Saved model:", model_path)
print(f"Model size: {model_size_mb:.4f} MB")
print("[PASS] Saved model predictions verified")

# ============================================================
# 10. LOCAL INFERENCE LATENCY
# ============================================================

section("LOCAL INFERENCE LATENCY")

# Warm-up predictions.
for text in X_test.iloc[:10]:

    loaded_model.predict_proba([text])

latencies = []

# Three passes over the test inputs.
# Include TF-IDF transformation and probability prediction.

for _ in range(3):

    for text in X_test:

        start = time.perf_counter()

        loaded_model.predict_proba([text])

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

latencies = np.asarray(
    latencies,
    dtype=np.float64,
)

latency_summary = {
    "measurements": int(len(latencies)),
    "mean_ms": float(np.mean(latencies)),
    "median_ms": float(np.median(latencies)),
    "std_ms": float(np.std(latencies)),
    "p95_ms": float(np.percentile(latencies, 95)),
    "min_ms": float(np.min(latencies)),
    "max_ms": float(np.max(latencies)),
}

print(
    json.dumps(
        latency_summary,
        indent=4,
    )
)

pd.DataFrame({
    "latency_ms": latencies,
}).to_csv(
    RESULTS_DIR / "ml_local_latency.csv",
    index=False,
)

# ============================================================
# 11. LOAD ORIGINAL BASELINE PREDICTIONS
# ============================================================

section("LOADING ORIGINAL PHASE 2a PREDICTIONS")

original_ml = read_csv(
    ORIGINAL_DIR / "baseline_tfidf_logreg.csv"
)

original_llm = read_csv(
    ORIGINAL_DIR
    / "chatgpt_zero_shot_50_predictions.csv"
)

llm_ids = read_csv(
    ORIGINAL_DIR / "chatgpt_50_test_ids.csv"
)

for name, df in [
    ("Original ML", original_ml),
    ("Original ChatGPT", original_llm),
]:
    validate_ids(df, name)
    validate_labels(df, name)

validate_ids(llm_ids, "ChatGPT selected IDs")

assert len(original_ml) == 160
assert len(original_llm) == 50
assert len(llm_ids) == 50

assert set(original_ml["id"]) == set(test["id"])

assert set(original_llm["id"]) == set(llm_ids["id"])

assert set(llm_ids["id"]).issubset(
    set(test["id"])
)

# Verify original random subset selection.
selected_again = test.sample(
    n=50,
    random_state=SEED,
)

subset_matches = (
    set(selected_again["id"]) == set(llm_ids["id"])
)

print("[PASS] Original ML predictions: 160")
print("[PASS] Original ChatGPT predictions: 50")

print(
    "Original ChatGPT random subset reproduced:",
    subset_matches,
)

# ============================================================
# 12. VERIFY ML REPRODUCTION
# ============================================================

section("VERIFYING ORIGINAL ML REPRODUCTION")

comparison = original_ml.merge(
    reproduced,
    on="id",
    how="inner",
    validate="one_to_one",
    suffixes=("_original", "_reproduced"),
)

assert len(comparison) == 160

comparison["matches"] = (
    comparison["ground_truth_original"]
    == comparison["ground_truth_reproduced"]
)

matching_predictions = int(
    comparison["matches"].sum()
)

prediction_match_rate = float(
    comparison["matches"].mean()
)

print(
    f"Matching predictions: "
    f"{matching_predictions}/160"
)

print(
    f"Prediction agreement: "
    f"{prediction_match_rate:.2%}"
)

if matching_predictions == 160:

    print("[PASS] Exact prediction reproduction")

else:

    print(
        "[NOTICE] Predictions differ from original."
    )

    print(
        "Check package versions and numerical differences."
    )

comparison.to_csv(
    PRIVATE_DIR / "ml_reproduction_comparison.csv",
    index=False,
)

comparison[
    ~comparison["matches"]
].to_csv(
    PRIVATE_DIR / "ml_reproduction_mismatches.csv",
    index=False,
)

# ============================================================
# 13. LOAD OFFICIAL TEST GROUND TRUTH
# ============================================================

# Test ground truth is loaded only after model training
# and prediction generation have been completed.

section("LOADING OFFICIAL TEST GROUND TRUTH")

solution = read_csv(
    DATA_DIR / "solution.csv"
)

validate_ids(solution, "Official solution")
validate_labels(solution, "Official solution")

assert set(solution["id"]) == set(test["id"])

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

print("Official test labels:", len(solution))

print(
    solution.groupby("Usage").size()
)

# ============================================================
# 14. EVALUATION HELPERS
# ============================================================

metric_rows = []
class_rows = []


def evaluate(
    predictions,
    model_id,
    split_name,
    evaluation_scope,
):

    merged = predictions.merge(
        solution[
            ["id", "ground_truth", "Usage"]
        ],
        on="id",
        how="left",
        validate="one_to_one",
        suffixes=("_pred", "_true"),
    )

    assert merged["ground_truth_true"].notna().all()

    if split_name.lower() in ["public", "private"]:

        merged = merged[
            merged["Usage"] == split_name.lower()
        ].copy()

    y_true = merged["ground_truth_true"]
    y_pred = merged["ground_truth_pred"]

    assert len(merged) > 0

    metrics = {
        "model_id": model_id,
        "evaluation_scope": evaluation_scope,
        "split": split_name,
        "samples": int(len(merged)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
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
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
    }

    metric_rows.append(metrics)

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
        output_dict=True,
    )

    for label in LABELS:

        class_rows.append({
            "model_id": model_id,
            "evaluation_scope": evaluation_scope,
            "split": split_name,
            "class": label,
            "precision": float(
                report[label]["precision"]
            ),
            "recall": float(
                report[label]["recall"]
            ),
            "f1": float(
                report[label]["f1-score"]
            ),
            "support": int(
                report[label]["support"]
            ),
            "predicted_count": int(
                (y_pred == label).sum()
            ),
        })

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    filename = (
        f"{model_id}_{split_name.lower()}"
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        RESULTS_DIR
        / f"{filename}_confusion_matrix.csv"
    )

    merged["correct"] = (
        y_true == y_pred
    )

    merged.to_csv(
        PRIVATE_DIR / f"{filename}_predictions.csv",
        index=False,
    )

    merged[
        ~merged["correct"]
    ].to_csv(
        PRIVATE_DIR / f"{filename}_errors.csv",
        index=False,
    )

    print(
        f"{model_id} | {split_name} | "
        f"n={len(merged)} | "
        f"Macro-F1={metrics['macro_f1']:.6f} | "
        f"Accuracy={metrics['accuracy']:.2%}"
    )

    return metrics, cm


def plot_confusion(cm, title, filename):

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
        linewidths=0.5,
        cbar=False,
        ax=ax,
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground-truth class")
    ax.set_title(title)

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    save_figure(fig, filename)


# ============================================================
# 15. FULL-TEST ML BASELINE EVALUATION
# ============================================================

section("FULL-TEST ML BASELINE EVALUATION")

for model_id, predictions in [
    ("phase2a_ml_original", original_ml),
    ("phase2a_ml_reproduced", reproduced),
]:

    for split_name in [
        "Full",
        "Public",
        "Private",
    ]:

        metrics, cm = evaluate(
            predictions,
            model_id,
            split_name,
            "full_test",
        )

        if split_name == "Full":

            plot_confusion(
                cm,
                f"{model_id.replace('_', ' ').title()}",
                f"{model_id}_confusion_matrix.png",
            )

# ============================================================
# 16. ORIGINAL CHATGPT SUBSET EVALUATION
# ============================================================

section("ORIGINAL CHATGPT 50-SAMPLE EVALUATION")

llm_metrics, llm_cm = evaluate(
    original_llm,
    "phase2a_chatgpt_original",
    "Subset50",
    "original_50_sample_subset",
)

plot_confusion(
    llm_cm,
    "Original ChatGPT Baseline (50 Samples)",
    "phase2a_chatgpt_confusion_matrix.png",
)

# ============================================================
# 17. FAIR COMPARISON ON THE SAME 50 SAMPLES
# ============================================================

section("MATCHED 50-SAMPLE BASELINE COMPARISON")

ml_subset = original_ml[
    original_ml["id"].isin(llm_ids["id"])
].copy()

assert len(ml_subset) == 50

ml_subset_metrics, _ = evaluate(
    ml_subset,
    "phase2a_ml_original",
    "Subset50",
    "original_50_sample_subset",
)

majority_label = (
    train["ground_truth"].value_counts().idxmax()
)

majority_subset = pd.DataFrame({
    "id": llm_ids["id"],
    "ground_truth": majority_label,
})

majority_subset_metrics, _ = evaluate(
    majority_subset,
    "majority_baseline",
    "Subset50",
    "original_50_sample_subset",
)

subset_truth = solution[
    solution["id"].isin(llm_ids["id"])
]

print("\nGround-truth distribution in 50-sample subset:")

print(
    subset_truth["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

# ============================================================
# 18. SAVE EVALUATION RESULTS
# ============================================================

section("SAVING BASELINE EVALUATION RESULTS")

all_metrics = pd.DataFrame(metric_rows)

per_class = pd.DataFrame(class_rows)

all_metrics.to_csv(
    RESULTS_DIR / "baseline_all_metrics.csv",
    index=False,
)

per_class.to_csv(
    RESULTS_DIR / "baseline_per_class_metrics.csv",
    index=False,
)

full_test = all_metrics[
    all_metrics["split"] == "Full"
].copy()

full_test.to_csv(
    RESULTS_DIR / "baseline_full_test_metrics.csv",
    index=False,
)

subset_metrics = all_metrics[
    all_metrics["split"] == "Subset50"
].copy()

subset_metrics.to_csv(
    RESULTS_DIR / "baseline_matched_subset_metrics.csv",
    index=False,
)

# ============================================================
# 19. MATCHED SUBSET COMPARISON FIGURE
# ============================================================

plot_data = pd.DataFrame([
    {
        "model": "TF-IDF + LR",
        "macro_f1": ml_subset_metrics["macro_f1"],
        "accuracy": ml_subset_metrics["accuracy"],
    },
    {
        "model": "ChatGPT",
        "macro_f1": llm_metrics["macro_f1"],
        "accuracy": llm_metrics["accuracy"],
    },
    {
        "model": "Majority",
        "macro_f1": majority_subset_metrics["macro_f1"],
        "accuracy": majority_subset_metrics["accuracy"],
    },
])

fig, ax = plt.subplots(
    figsize=(8, 5.5)
)

x = np.arange(len(plot_data))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    plot_data["macro_f1"],
    width,
    label="Macro-F1",
    color="#4676C4",
)

bars2 = ax.bar(
    x + width / 2,
    plot_data["accuracy"],
    width,
    label="Accuracy",
    color="#27866B",
)

ax.bar_label(
    bars1,
    fmt="%.3f",
    padding=3,
)

ax.bar_label(
    bars2,
    fmt="%.3f",
    padding=3,
)

ax.set_xticks(x)
ax.set_xticklabels(plot_data["model"])
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")

ax.set_title(
    "Original Baselines: Matched 50-Sample Comparison"
)

ax.legend()

save_figure(
    fig,
    "matched_50_sample_comparison.png",
)

# ============================================================
# 20. VERIFY ORIGINAL KAGGLE SCORE
# ============================================================

section("KAGGLE BASELINE SCORE VERIFICATION")

original_private = all_metrics[
    (all_metrics["model_id"] == "phase2a_ml_original")
    & (all_metrics["split"] == "Private")
].iloc[0]

recorded_kaggle_score = 0.38226

calculated_private_score = float(
    original_private["macro_f1"]
)

difference = abs(
    calculated_private_score
    - recorded_kaggle_score
)

# Allow for the precision of the recorded leaderboard score.
kaggle_matches = bool(
    difference <= 0.00001
)

print(
    f"Recorded Kaggle score: "
    f"{recorded_kaggle_score:.6f}"
)

print(
    f"Calculated private score: "
    f"{calculated_private_score:.6f}"
)

print(f"Absolute difference: {difference:.8f}")
print("Score consistent:", kaggle_matches)

# ============================================================
# 21. SAVE SUMMARY JSON
# ============================================================

original_full = full_test[
    full_test["model_id"] == "phase2a_ml_original"
].iloc[0]

reproduced_full = full_test[
    full_test["model_id"] == "phase2a_ml_reproduced"
].iloc[0]

summary = {
    "training_samples": int(len(train)),
    "test_samples": int(len(test)),
    "original_llm_samples": int(len(original_llm)),
    "random_seed": SEED,
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "ml_cv_macro_f1": float(cv_macro_f1),
    "ml_cv_accuracy": float(cv_accuracy),
    "ml_cv_time_seconds": float(cv_time),
    "ml_training_time_seconds": float(training_time),
    "ml_model_size_mb": float(model_size_mb),
    "ml_model_filename": model_path.name,
    "ml_matching_predictions": matching_predictions,
    "ml_prediction_match_rate": prediction_match_rate,
    "ml_exact_reproduction": bool(
        matching_predictions == 160
    ),
    "original_ml_full_macro_f1": float(
        original_full["macro_f1"]
    ),
    "original_ml_full_accuracy": float(
        original_full["accuracy"]
    ),
    "reproduced_ml_full_macro_f1": float(
        reproduced_full["macro_f1"]
    ),
    "reproduced_ml_full_accuracy": float(
        reproduced_full["accuracy"]
    ),
    "original_ml_private_macro_f1": (
        calculated_private_score
    ),
    "recorded_kaggle_private_score": (
        recorded_kaggle_score
    ),
    "kaggle_score_consistent": kaggle_matches,
    "original_llm_subset_reproduced": bool(
        subset_matches
    ),
    "original_llm_macro_f1": float(
        llm_metrics["macro_f1"]
    ),
    "original_llm_accuracy": float(
        llm_metrics["accuracy"]
    ),
    "ml_matched_subset_macro_f1": float(
        ml_subset_metrics["macro_f1"]
    ),
    "majority_matched_subset_macro_f1": float(
        majority_subset_metrics["macro_f1"]
    ),
    "llm_subset_ground_truth_distribution": {
        label: int(
            (subset_truth["ground_truth"] == label).sum()
        )
        for label in LABELS
    },
    "local_latency": latency_summary,
    "llm_full_test_status": "pending",
    "deployed_latency_status": "pending",
}

with (
    RESULTS_DIR / "baseline_summary.json"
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
# 22. FINAL REPORT
# ============================================================

section("BASELINE REPRODUCTION AND EVALUATION COMPLETED")

print("\nFull-test results:")

print(
    full_test[
        [
            "model_id",
            "samples",
            "macro_f1",
            "accuracy",
        ]
    ].round(6).to_string(index=False)
)

print("\nMatched 50-sample comparison:")

print(
    subset_metrics[
        [
            "model_id",
            "samples",
            "macro_f1",
            "accuracy",
        ]
    ].round(6).to_string(index=False)
)

print("\nFinal summary:")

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

print("\nSaved model:")
print(model_path)

print("\nBaseline analysis completed successfully.")
