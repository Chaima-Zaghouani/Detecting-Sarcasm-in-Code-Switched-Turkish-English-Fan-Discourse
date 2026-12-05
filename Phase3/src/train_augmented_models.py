
import json
import re
import time
import html
import hashlib
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from threadpoolctl import threadpool_limits

# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
PROCESSED = DATA / "augmentation" / "processed"

MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "augmentation" / "training"
FIGURES = RESULTS / "figures"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 3

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

VERSIONS = ["V1", "V2", "V3"]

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


def features(df):

    # Match the selected reply-only competition architecture.
    # No platform, provenance, timestamp or label information.

    return df[["reply"]].apply(
        lambda col: col.str.strip()
    ).to_numpy(dtype=object)


def labels(df):

    return df["ground_truth"].to_numpy()


def require(condition, message):

    if not condition:
        raise ValueError(message)


def macro_f1(y_true, y_pred):

    return f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )


# ============================================================
# Load datasets
# ============================================================

TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"

train_hash = sha256(TRAIN_PATH)
test_hash = sha256(TEST_PATH)

train = load_csv(TRAIN_PATH)
test = load_csv(TEST_PATH)

train_v2 = load_csv(
    PROCESSED / "train_v2.csv"
)

train_v3 = load_csv(
    PROCESSED / "train_v3.csv"
)

provenance = load_csv(
    PROCESSED / "augmentation_provenance.csv"
)

require(len(train) == 640, "Invalid V1 size")
require(len(train_v2) == 834, "Invalid V2 size")
require(len(train_v3) == 928, "Invalid V3 size")
require(len(test) == 160, "Invalid test size")

original_ids = set(train["id"])
test_ids = set(test["id"])

synthetic_ids = set(provenance["id"])

datasets = {
    "V1": train,
    "V2": train_v2,
    "V3": train_v3
}

for version, df in datasets.items():

    require(
        not df["id"].duplicated().any(),
        f"{version}: duplicate IDs"
    )

    require(
        not df["id"].isin(test_ids).any(),
        f"{version}: test ID leakage"
    )

    require(
        df["ground_truth"].isin(LABELS).all(),
        f"{version}: invalid labels"
    )

    original_rows = df[
        df["id"].isin(original_ids)
    ].reset_index(drop=True)

    require(
        original_rows.equals(
            train.reset_index(drop=True)
        ),
        f"{version}: original rows changed"
    )

# ============================================================
# Separate original and synthetic samples
# ============================================================

synthetic = {}

for version, df in datasets.items():

    synthetic[version] = df[
        ~df["id"].isin(original_ids)
    ].copy()

    require(
        synthetic[version]["id"].isin(
            synthetic_ids
        ).all(),
        f"{version}: missing provenance"
    )

require(len(synthetic["V1"]) == 0, "Invalid V1")
require(len(synthetic["V2"]) == 194, "Invalid V2")
require(len(synthetic["V3"]) == 288, "Invalid V3")

# ============================================================
# Model architecture
# ============================================================

def build_model():

    transformer = ColumnTransformer(
        transformers=[
            (
                "reply_word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True
                ),
                0
            ),
            (
                "reply_char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=35000,
                    sublinear_tf=True
                ),
                0
            )
        ]
    )

    classifier = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED
    )

    return Pipeline([
        ("features", transformer),
        ("classifier", classifier)
    ])


# ============================================================
# Build shared grouped validation folds
# ============================================================

groups = np.array([
    normalize(parent) or f"empty-{i}"
    for i, parent in enumerate(
        train["parent_comment"]
    )
])

y_original = labels(train)

folds = None
selected_split_seed = None

for split_seed in range(SEED, SEED + 200):

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=split_seed
    )

    candidate_folds = list(
        splitter.split(
            features(train),
            y_original,
            groups
        )
    )

    valid = all(
        set(y_original[tr]) == set(LABELS)
        and set(y_original[va]) == set(LABELS)
        for tr, va in candidate_folds
    )

    if valid:

        folds = candidate_folds
        selected_split_seed = split_seed
        break

require(
    folds is not None,
    "Could not construct folds containing all classes"
)

print("=" * 80)
print("SARCASMLENS AUGMENTATION EXPERIMENT")
print("=" * 80)

print("Model: Word + Character TF-IDF + Logistic Regression")
print("Split seed:", selected_split_seed)
print("Validation: Original samples only")
print("Synthetic labels: Pending human verification")

# ============================================================
# Save fold assignments
# ============================================================

fold_assignments = []

for fold, (tr_idx, va_idx) in enumerate(
    folds,
    start=1
):

    require(
        not set(groups[tr_idx]).intersection(
            groups[va_idx]
        ),
        "Parent group leakage"
    )

    for idx in va_idx:

        fold_assignments.append({
            "id": train.iloc[idx]["id"],
            "validation_fold": fold
        })

pd.DataFrame(fold_assignments).to_csv(
    RESULTS / "validation_fold_assignments.csv",
    index=False
)

# ============================================================
# Cross-validation
# ============================================================

cv_rows = []
cv_class_rows = []
oof_rows = []

for version in VERSIONS:

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION:", version)
    print("=" * 70)

    for fold, (tr_idx, va_idx) in enumerate(
        folds,
        start=1
    ):

        real_train = train.iloc[tr_idx].copy()
        real_val = train.iloc[va_idx].copy()

        val_parents = set(
            real_val["parent_comment"].map(normalize)
        )

        val_replies = set(
            real_val["reply"].map(normalize)
        )

        aug = synthetic[version].copy()

        # Prevent exact synthetic overlap with validation folds.

        aug = aug[
            ~aug["parent_comment"].map(normalize).isin(
                val_parents
            )
            &
            ~aug["reply"].map(normalize).isin(
                val_replies
            )
        ].copy()

        fold_train = pd.concat(
            [real_train, aug],
            ignore_index=True
        )

        require(
            not fold_train["id"].isin(
                real_val["id"]
            ).any(),
            "Validation ID leakage"
        )

        require(
            not real_val["id"].isin(
                synthetic_ids
            ).any(),
            "Synthetic validation contamination"
        )

        model = build_model()

        with threadpool_limits(limits=1):

            start = time.perf_counter()

            model.fit(
                features(fold_train),
                labels(fold_train)
            )

            training_seconds = (
                time.perf_counter() - start
            )

            predictions = model.predict(
                features(real_val)
            )

        score = macro_f1(
            labels(real_val),
            predictions
        )

        accuracy = accuracy_score(
            labels(real_val),
            predictions
        )

        cv_rows.append({
            "version": version,
            "fold": fold,
            "original_training_samples": len(real_train),
            "synthetic_training_samples": len(aug),
            "synthetic_excluded": (
                len(synthetic[version]) - len(aug)
            ),
            "total_training_samples": len(fold_train),
            "validation_samples": len(real_val),
            "macro_f1": score,
            "accuracy": accuracy,
            "training_seconds": training_seconds
        })

        p, r, f, s = precision_recall_fscore_support(
            labels(real_val),
            predictions,
            labels=LABELS,
            zero_division=0
        )

        for i, label in enumerate(LABELS):

            cv_class_rows.append({
                "version": version,
                "fold": fold,
                "class": label,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i])
            })

        for sample_id, actual, predicted in zip(
            real_val["id"],
            labels(real_val),
            predictions
        ):

            oof_rows.append({
                "version": version,
                "fold": fold,
                "id": sample_id,
                "ground_truth": actual,
                "prediction": predicted
            })

        print(
            f"Fold {fold} | "
            f"Train: {len(fold_train)} | "
            f"Validation: {len(real_val)} | "
            f"Macro-F1: {score:.6f} | "
            f"Accuracy: {accuracy:.6f}"
        )

# ============================================================
# Save cross-validation results
# ============================================================

cv_df = pd.DataFrame(cv_rows)
cv_class_df = pd.DataFrame(cv_class_rows)
oof_df = pd.DataFrame(oof_rows)

cv_df.to_csv(
    RESULTS / "cv_fold_metrics.csv",
    index=False
)

cv_class_df.to_csv(
    RESULTS / "cv_per_class_metrics.csv",
    index=False
)

# Keep sample-level predictions private.

PRIVATE = RESULTS / "private"
PRIVATE.mkdir(exist_ok=True)

oof_df.to_csv(
    PRIVATE / "oof_predictions.csv",
    index=False
)

cv_summary = cv_df.groupby(
    "version",
    sort=False
).agg(
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std"),
    mean_accuracy=("accuracy", "mean"),
    mean_training_seconds=("training_seconds", "mean")
).reset_index()

pooled_scores = {}

for version in VERSIONS:

    subset = oof_df[
        oof_df["version"] == version
    ]

    require(
        len(subset) == len(train)
        and not subset["id"].duplicated().any(),
        f"{version}: invalid OOF predictions"
    )

    pooled_scores[version] = macro_f1(
        subset["ground_truth"],
        subset["prediction"]
    )

cv_summary["pooled_oof_macro_f1"] = (
    cv_summary["version"].map(pooled_scores)
)

cv_summary = cv_summary.sort_values(
    "mean_macro_f1",
    ascending=False,
    kind="stable"
).reset_index(drop=True)

cv_summary.to_csv(
    RESULTS / "cv_summary.csv",
    index=False
)

# Select before accessing test labels.

selected_version = cv_summary.iloc[0]["version"]

selection = {
    "selected_version": selected_version,
    "selection_metric": "mean_cv_macro_f1",
    "selected_before_test_evaluation": True,
    "split_seed": selected_split_seed,
    "validation_samples": "original_only",
    "synthetic_human_verified": False
}

with open(
    RESULTS / "cv_model_selection.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(selection, f, indent=4)

print("\nCROSS-VALIDATION SUMMARY\n")
print(cv_summary.to_string(index=False))

print("\nCV-selected version:", selected_version)

# ============================================================
# Load original test labels for evaluation only
# ============================================================

solution = load_csv(
    DATA / "solution.csv"
)

require(
    not solution["id"].duplicated().any(),
    "Duplicate solution IDs"
)

require(
    set(solution["id"]) == set(test["id"]),
    "Test/solution ID mismatch"
)

solution_index = solution.set_index("id")

y_test = solution_index.loc[
    test["id"],
    "ground_truth"
].to_numpy()

require(
    set(y_test) == set(LABELS),
    "Unexpected test labels"
)

X_test = features(test)

# ============================================================
# Final training and test evaluation
# ============================================================

test_rows = []
test_class_rows = []
prediction_rows = []
latency_rows = []

for version in VERSIONS:

    print("\n" + "=" * 70)
    print("FINAL TRAINING:", version)
    print("=" * 70)

    df = datasets[version]

    model = build_model()

    with threadpool_limits(limits=1):

        start = time.perf_counter()

        model.fit(
            features(df),
            labels(df)
        )

        training_seconds = (
            time.perf_counter() - start
        )

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)

        # Warmup

        for i in range(10):

            model.predict_proba(
                X_test[i:i + 1]
            )

        timings = []

        for repeat in range(3):

            for i in range(len(X_test)):

                start = time.perf_counter_ns()

                model.predict_proba(
                    X_test[i:i + 1]
                )

                elapsed_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

                timings.append(elapsed_ms)

                latency_rows.append({
                    "version": version,
                    "repeat": repeat + 1,
                    "latency_ms": elapsed_ms
                })

    # Preserve existing deployed baseline artifact.

    model_path = MODELS / (
        f"sarcasmlens_augmentation_{version.lower()}.joblib"
    )

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    loaded = joblib.load(model_path)

    require(
        np.array_equal(
            loaded.predict(X_test),
            predictions
        ),
        "Reload prediction mismatch"
    )

    score = macro_f1(
        y_test,
        predictions
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    p, r, f, s = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=LABELS,
        zero_division=0
    )

    test_rows.append({
        "version": version,
        "training_samples": len(df),
        "synthetic_samples": len(synthetic[version]),
        "test_samples": len(test),
        "macro_f1": score,
        "accuracy": accuracy,
        "non_sarcastic_f1": float(f[0]),
        "ambiguous_f1": float(f[1]),
        "sarcastic_f1": float(f[2]),
        "training_seconds": training_seconds,
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95)),
        "model_size_mib": (
            model_path.stat().st_size / 1024**2
        ),
        "model_file": model_path.name,
        "model_sha256": sha256(model_path),
        "selected_by_cv": version == selected_version
    })

    for i, label in enumerate(LABELS):

        test_class_rows.append({
            "version": version,
            "class": label,
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i])
        })

    for sample_id, actual, predicted, prob in zip(
        test["id"],
        y_test,
        predictions,
        probabilities
    ):

        prediction_rows.append({
            "version": version,
            "id": sample_id,
            "ground_truth": actual,
            "prediction": predicted,
            "confidence": float(np.max(prob))
        })

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    ).to_csv(
        RESULTS / f"confusion_matrix_{version.lower()}.csv"
    )

    print(f"Test Macro-F1: {score:.6f}")
    print(f"Test Accuracy: {accuracy:.6f}")
    print(f"Sarcastic F1: {f[2]:.6f}")
    print(f"Mean latency: {np.mean(timings):.4f} ms")
    print("Model saved:", model_path.name)

# ============================================================
# Save final results
# ============================================================

test_df = pd.DataFrame(test_rows)
test_class_df = pd.DataFrame(test_class_rows)

test_df.to_csv(
    RESULTS / "test_model_comparison.csv",
    index=False
)

test_class_df.to_csv(
    RESULTS / "test_per_class_metrics.csv",
    index=False
)

pd.DataFrame(prediction_rows).to_csv(
    PRIVATE / "test_predictions.csv",
    index=False
)

pd.DataFrame(latency_rows).to_csv(
    RESULTS / "latency_measurements.csv",
    index=False
)

comparison = cv_summary.merge(
    test_df,
    on="version"
)

comparison.to_csv(
    RESULTS / "final_augmentation_comparison.csv",
    index=False
)

# ============================================================
# Figures
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

colors = ["#64748b", "#2563eb", "#0f766e"]

ordered_cv = cv_summary.set_index(
    "version"
).loc[VERSIONS]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    VERSIONS,
    ordered_cv["mean_macro_f1"],
    yerr=ordered_cv["std_macro_f1"],
    capsize=5,
    color=colors
)

ax.bar_label(bars, fmt="%.4f", padding=5)

ax.set_ylabel("Mean Macro-F1")
ax.set_title("Real-Only Grouped Cross-Validation")
ax.set_ylim(0, 1)

fig.tight_layout()

fig.savefig(
    FIGURES / "cv_macro_f1_comparison.png",
    dpi=300
)

plt.close(fig)

# Test macro-F1 comparison

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    test_df["version"],
    test_df["macro_f1"],
    color=colors
)

ax.bar_label(bars, fmt="%.4f", padding=5)

ax.set_ylabel("Macro-F1")
ax.set_title("Retrospective Original Test Evaluation")
ax.set_ylim(0, 1)

fig.tight_layout()

fig.savefig(
    FIGURES / "test_macro_f1_comparison.png",
    dpi=300
)

plt.close(fig)

# Per-class comparison

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(LABELS))
width = 0.24

for i, version in enumerate(VERSIONS):

    subset = test_class_df[
        test_class_df["version"] == version
    ].set_index("class").loc[LABELS]

    bars = ax.bar(
        x + (i - 1) * width,
        subset["f1"],
        width,
        label=version,
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("F1-score")
ax.set_ylim(0, 1.1)
ax.set_title("Per-Class Test Performance")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "test_per_class_f1.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# Final reproducibility summary
# ============================================================

require(
    sha256(TRAIN_PATH) == train_hash,
    "Original training file modified"
)

require(
    sha256(TEST_PATH) == test_hash,
    "Original test file modified"
)

summary = {
    "experiment": "preliminary_synthetic_augmentation",
    "architecture": "Word + Character TF-IDF + Logistic Regression",
    "input_features": ["reply"],
    "class_weight": "balanced",
    "regularization_C": 2.0,
    "random_seed": SEED,
    "split_seed": selected_split_seed,
    "n_splits": N_SPLITS,
    "validation_policy": "original-only grouped folds",
    "selection_metric": "mean_cv_macro_f1",
    "cv_selected_version": selected_version,
    "original_train_unchanged": True,
    "original_test_unchanged": True,
    "synthetic_provenance_preserved": True,
    "human_verification_completed": False,
    "test_evaluation_type": "retrospective",
    "test_sarcastic_support": int(
        np.sum(y_test == "sarcastic")
    ),
    "confidence_calibrated": False,
    "latency_type": "local CPU predict_proba",
    "deployed_latency_measured": False,
    "cv_results": cv_summary.to_dict(orient="records"),
    "test_results": test_df.to_dict(orient="records")
}

with open(
    RESULTS / "augmentation_training_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 80)
print("FINAL AUGMENTATION COMPARISON")
print("=" * 80)

print(
    comparison[[
        "version",
        "training_samples",
        "mean_macro_f1",
        "std_macro_f1",
        "macro_f1",
        "accuracy",
        "ambiguous_f1",
        "sarcastic_f1",
        "mean_latency_ms"
    ]].to_string(index=False)
)

print("\nCV-selected model:", selected_version)

print("Original train/test files unchanged.")
print("Existing V1 deployment artifact preserved.")
print("Human verification remains pending.")

print("\nResults directory:", RESULTS)

print("\nTRAINING COMPLETED SUCCESSFULLY")
