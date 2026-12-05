
import json
import time
import hashlib
import html
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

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

PROCESSED = (
    DATA / "augmentation" / "processed"
)

PREVIOUS = (
    ROOT / "results" / "augmentation" / "training"
)

RESULTS = (
    ROOT / "results" / "context_models"
)

FIGURES = RESULTS / "figures"
PRIVATE = RESULTS / "private"
MODELS = ROOT / "models"

for directory in [
    RESULTS,
    FIGURES,
    PRIVATE,
    MODELS
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

VERSIONS = ["V1", "V2", "V3"]

ARCHITECTURES = [
    "context_lr",
    "context_svm"
]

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

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.casefold()

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def features(df):

    # Only textual features are used.
    # Synthetic provenance and platform metadata
    # are intentionally excluded.

    return df[
        ["reply", "parent_comment"]
    ].apply(
        lambda col: col.str.strip()
    ).to_numpy(dtype=object)


def labels(df):

    return df["ground_truth"].to_numpy()


def macro_f1(y_true, y_pred):

    return f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )


def class_metrics(y_true, y_pred):

    p, r, f, s = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    return {
        label: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i])
        }

        for i, label in enumerate(LABELS)
    }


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

datasets = {
    "V1": train,
    "V2": train_v2,
    "V3": train_v3
}

expected_sizes = {
    "V1": 640,
    "V2": 834,
    "V3": 928
}

original_ids = set(train["id"])
test_ids = set(test["id"])
synthetic_ids = set(provenance["id"])

require(
    len(test) == 160,
    "Unexpected test size"
)

require(
    not train["id"].duplicated().any(),
    "Duplicate original training IDs"
)

require(
    not test["id"].duplicated().any(),
    "Duplicate test IDs"
)

require(
    not provenance["id"].duplicated().any(),
    "Duplicate provenance IDs"
)

synthetic = {}

for version, df in datasets.items():

    require(
        len(df) == expected_sizes[version],
        f"Invalid dataset size: {version}"
    )

    require(
        not df["id"].duplicated().any(),
        f"Duplicate IDs: {version}"
    )

    require(
        not df["id"].isin(test_ids).any(),
        f"Test leakage: {version}"
    )

    require(
        df["ground_truth"].isin(LABELS).all(),
        f"Invalid labels: {version}"
    )

    original_rows = df[
        df["id"].isin(original_ids)
    ].reset_index(drop=True)

    require(
        original_rows.equals(
            train.reset_index(drop=True)
        ),
        f"Original rows changed: {version}"
    )

    synthetic[version] = df[
        ~df["id"].isin(original_ids)
    ].copy()

    require(
        synthetic[version]["id"].isin(
            synthetic_ids
        ).all(),
        f"Missing provenance: {version}"
    )

    require(
        not synthetic[version]["reply"]
        .map(normalize)
        .isin(test["reply"].map(normalize))
        .any(),
        f"Synthetic test reply overlap: {version}"
    )

    require(
        not synthetic[version]["parent_comment"]
        .map(normalize)
        .isin(test["parent_comment"].map(normalize))
        .any(),
        f"Synthetic test parent overlap: {version}"
    )

# ============================================================
# Reuse previous validation folds
# ============================================================

fold_file = (
    PREVIOUS / "validation_fold_assignments.csv"
)

require(
    fold_file.exists(),
    "Previous validation folds not found"
)

fold_assignments = load_csv(fold_file)

require(
    not fold_assignments["id"].duplicated().any(),
    "Duplicate fold assignments"
)

require(
    set(fold_assignments["id"]) == original_ids,
    "Fold assignment IDs do not match original train"
)

fold_map = fold_assignments.set_index(
    "id"
)["validation_fold"].astype(int)

require(
    set(fold_map) == {1, 2, 3},
    "Invalid fold numbers"
)

train_folds = train["id"].map(
    fold_map
).to_numpy()

folds = []

for fold in [1, 2, 3]:

    tr_idx = np.flatnonzero(
        train_folds != fold
    )

    va_idx = np.flatnonzero(
        train_folds == fold
    )

    tr_parents = set(
        train.iloc[tr_idx]["parent_comment"]
        .map(normalize)
    )

    va_parents = set(
        train.iloc[va_idx]["parent_comment"]
        .map(normalize)
    )

    require(
        not tr_parents.intersection(va_parents),
        f"Parent leakage in fold {fold}"
    )

    require(
        set(labels(train.iloc[tr_idx])) == set(LABELS),
        f"Missing training class in fold {fold}"
    )

    require(
        set(labels(train.iloc[va_idx])) == set(LABELS),
        f"Missing validation class in fold {fold}"
    )

    folds.append(
        (tr_idx, va_idx)
    )

fold_assignments.to_csv(
    PRIVATE / "validation_fold_assignments.csv",
    index=False
)

# ============================================================
# Model architectures
# ============================================================

def build_model(architecture):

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
            ),

            (
                "parent_word",

                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True
                ),

                1
            ),

            (
                "parent_char",

                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True
                ),

                1
            )
        ],

        transformer_weights={
            "reply_word": 1.0,
            "reply_char": 1.0,
            "parent_word": 0.5,
            "parent_char": 0.5
        }
    )

    if architecture == "context_lr":

        classifier = LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED
        )

    elif architecture == "context_svm":

        classifier = LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            random_state=SEED
        )

    else:

        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    return Pipeline([
        ("features", transformer),
        ("classifier", classifier)
    ])


# ============================================================
# Experiment configuration
# ============================================================

print("=" * 80)
print("SARCASMLENS CONTEXT-AWARE EXPERIMENT")
print("=" * 80)

print("Architectures:", ARCHITECTURES)
print("Dataset versions:", VERSIONS)
print("Input features: Parent comment + Reply")
print("Validation: Original samples only")
print("Validation folds: Reused from Step 14")
print("Synthetic labels: Pending human verification")

# ============================================================
# Cross-validation
# ============================================================

cv_rows = []
cv_class_rows = []
oof_rows = []

for architecture in ARCHITECTURES:

    for version in VERSIONS:

        candidate = (
            f"{architecture}_{version.lower()}"
        )

        print("\n" + "=" * 70)
        print("CROSS-VALIDATION:", candidate)
        print("=" * 70)

        for fold, (tr_idx, va_idx) in enumerate(
            folds,
            start=1
        ):

            real_train = train.iloc[tr_idx].copy()
            real_val = train.iloc[va_idx].copy()

            val_parents = set(
                real_val["parent_comment"]
                .map(normalize)
            )

            val_replies = set(
                real_val["reply"]
                .map(normalize)
            )

            aug = synthetic[version].copy()

            # Remove synthetic samples overlapping
            # the current validation fold.

            aug = aug[
                ~aug["parent_comment"]
                .map(normalize)
                .isin(val_parents)

                &

                ~aug["reply"]
                .map(normalize)
                .isin(val_replies)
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

            model = build_model(
                architecture
            )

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

            y_val = labels(real_val)

            score = macro_f1(
                y_val,
                predictions
            )

            accuracy = accuracy_score(
                y_val,
                predictions
            )

            metrics = class_metrics(
                y_val,
                predictions
            )

            cv_rows.append({

                "candidate": candidate,

                "architecture": architecture,

                "dataset_version": version,

                "fold": fold,

                "original_training_samples":
                    len(real_train),

                "synthetic_training_samples":
                    len(aug),

                "synthetic_excluded":
                    len(synthetic[version]) - len(aug),

                "total_training_samples":
                    len(fold_train),

                "validation_samples":
                    len(real_val),

                "macro_f1": score,

                "accuracy": accuracy,

                "non_sarcastic_f1":
                    metrics["non-sarcastic"]["f1"],

                "ambiguous_f1":
                    metrics["ambiguous"]["f1"],

                "sarcastic_f1":
                    metrics["sarcastic"]["f1"],

                "training_seconds":
                    training_seconds
            })

            for label, values in metrics.items():

                cv_class_rows.append({

                    "candidate": candidate,

                    "fold": fold,

                    "class": label,

                    **values
                })

            for sample_id, actual, predicted in zip(
                real_val["id"],
                y_val,
                predictions
            ):

                oof_rows.append({

                    "candidate": candidate,

                    "fold": fold,

                    "id": sample_id,

                    "ground_truth": actual,

                    "prediction": predicted
                })

            print(
                f"Fold {fold} | "
                f"Train: {len(fold_train)} | "
                f"Val: {len(real_val)} | "
                f"Macro-F1: {score:.6f} | "
                f"Sarcastic F1: "
                f"{metrics['sarcastic']['f1']:.6f} | "
                f"Accuracy: {accuracy:.6f}"
            )

# ============================================================
# Cross-validation results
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

oof_df.to_csv(
    PRIVATE / "oof_predictions.csv",
    index=False
)

cv_summary = cv_df.groupby(

    [
        "candidate",
        "architecture",
        "dataset_version"
    ],

    sort=False

).agg(

    mean_macro_f1=("macro_f1", "mean"),

    std_macro_f1=("macro_f1", "std"),

    mean_accuracy=("accuracy", "mean"),

    mean_ambiguous_f1=("ambiguous_f1", "mean"),

    mean_sarcastic_f1=("sarcastic_f1", "mean"),

    mean_training_seconds=(
        "training_seconds",
        "mean"
    )

).reset_index()

pooled_macro = {}
pooled_sarcastic = {}

for candidate in cv_summary["candidate"]:

    subset = oof_df[
        oof_df["candidate"] == candidate
    ]

    require(
        len(subset) == len(train)
        and not subset["id"].duplicated().any(),
        f"Invalid OOF predictions: {candidate}"
    )

    pooled_macro[candidate] = macro_f1(
        subset["ground_truth"],
        subset["prediction"]
    )

    pooled_sarcastic[candidate] = f1_score(
        subset["ground_truth"],
        subset["prediction"],
        labels=["sarcastic"],
        average="macro",
        zero_division=0
    )

cv_summary["pooled_oof_macro_f1"] = (
    cv_summary["candidate"].map(
        pooled_macro
    )
)

cv_summary["pooled_oof_sarcastic_f1"] = (
    cv_summary["candidate"].map(
        pooled_sarcastic
    )
)

# Primary selection metric: mean CV Macro-F1.
# Sarcastic F1 is used as a secondary criterion.

cv_summary = cv_summary.sort_values(

    [
        "mean_macro_f1",
        "pooled_oof_sarcastic_f1"
    ],

    ascending=[False, False]

).reset_index(drop=True)

cv_summary.to_csv(
    RESULTS / "cv_summary.csv",
    index=False
)

# ============================================================
# Include previous reply-only candidates
# ============================================================

previous_cv = pd.read_csv(
    PREVIOUS / "cv_summary.csv"
)

previous_oof = load_csv(
    PREVIOUS / "private" / "oof_predictions.csv"
)

previous_candidates = []

for _, row in previous_cv.iterrows():

    version = row["version"]

    subset = previous_oof[
        previous_oof["version"] == version
    ]

    require(
        len(subset) == len(train)
        and not subset["id"].duplicated().any()
        and set(subset["id"]) == original_ids,
        f"Invalid previous OOF results: {version}"
    )

    sarc_f1 = f1_score(

        subset["ground_truth"],

        subset["prediction"],

        labels=["sarcastic"],

        average="macro",

        zero_division=0
    )

    previous_candidates.append({

        "candidate":
            f"reply_lr_{version.lower()}",

        "architecture":
            "reply_lr",

        "dataset_version":
            version,

        "mean_macro_f1":
            row["mean_macro_f1"],

        "std_macro_f1":
            row["std_macro_f1"],

        "mean_accuracy":
            row["mean_accuracy"],

        "pooled_oof_macro_f1":
            row["pooled_oof_macro_f1"],

        "pooled_oof_sarcastic_f1":
            sarc_f1
    })

overall_cv = pd.concat(

    [
        pd.DataFrame(previous_candidates),
        cv_summary
    ],

    ignore_index=True

).sort_values(

    [
        "mean_macro_f1",
        "pooled_oof_sarcastic_f1"
    ],

    ascending=[False, False]

).reset_index(drop=True)

overall_cv.insert(
    0,
    "rank",
    np.arange(1, len(overall_cv) + 1)
)

overall_cv.to_csv(
    RESULTS / "overall_cv_leaderboard.csv",
    index=False
)

selected_candidate = str(
    overall_cv.iloc[0]["candidate"]
)

print("\nCROSS-VALIDATION LEADERBOARD\n")

print(
    overall_cv[[
        "rank",
        "candidate",
        "mean_macro_f1",
        "pooled_oof_sarcastic_f1",
        "mean_accuracy"
    ]].to_string(index=False)
)

print(
    "\nCurrent CV-selected candidate:",
    selected_candidate
)

selection = {

    "selected_candidate":
        selected_candidate,

    "primary_metric":
        "mean_cv_macro_f1",

    "secondary_metric":
        "pooled_oof_sarcastic_f1",

    "selected_before_current_test_evaluation":
        True,

    "validation":
        "original_only_grouped_folds",

    "human_verification_completed":
        False
}

with open(
    RESULTS / "cv_selection.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        selection,
        f,
        indent=4
    )

# ============================================================
# Load test labels for retrospective evaluation
# ============================================================

solution = load_csv(
    DATA / "solution.csv"
)

require(
    not solution["id"].duplicated().any(),
    "Duplicate solution IDs"
)

require(
    set(solution["id"]) == test_ids,
    "Test and solution IDs do not match"
)

y_test = solution.set_index(
    "id"
).loc[
    test["id"],
    "ground_truth"
].to_numpy()

require(
    set(y_test) == set(LABELS),
    "Unexpected test labels"
)

X_test = features(test)

# ============================================================
# Final model training and testing
# ============================================================

test_rows = []
test_class_rows = []
prediction_rows = []
latency_rows = []

for architecture in ARCHITECTURES:

    for version in VERSIONS:

        candidate = (
            f"{architecture}_{version.lower()}"
        )

        print("\n" + "=" * 70)
        print("FINAL TRAINING:", candidate)
        print("=" * 70)

        df = datasets[version]

        model = build_model(
            architecture
        )

        with threadpool_limits(limits=1):

            start = time.perf_counter()

            model.fit(
                features(df),
                labels(df)
            )

            training_seconds = (
                time.perf_counter() - start
            )

            predictions = model.predict(
                X_test
            )

            # Comparable latency measurement:
            # predict() for both architectures.

            for i in range(10):

                model.predict(
                    X_test[i:i + 1]
                )

            timings = []

            for repeat in range(3):

                for i in range(len(X_test)):

                    start = time.perf_counter_ns()

                    model.predict(
                        X_test[i:i + 1]
                    )

                    elapsed = (
                        time.perf_counter_ns()
                        - start
                    ) / 1e6

                    timings.append(elapsed)

                    latency_rows.append({

                        "candidate": candidate,

                        "repeat": repeat + 1,

                        "latency_ms": elapsed
                    })

        model_path = MODELS / (
            f"sarcasmlens_{candidate}.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        reloaded = joblib.load(
            model_path
        )

        require(
            np.array_equal(
                reloaded.predict(X_test),
                predictions
            ),
            f"Reload mismatch: {candidate}"
        )

        score = macro_f1(
            y_test,
            predictions
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        metrics = class_metrics(
            y_test,
            predictions
        )

        test_rows.append({

            "candidate": candidate,

            "architecture": architecture,

            "dataset_version": version,

            "training_samples": len(df),

            "synthetic_samples":
                len(synthetic[version]),

            "test_samples": len(test),

            "macro_f1": score,

            "accuracy": accuracy,

            "non_sarcastic_f1":
                metrics["non-sarcastic"]["f1"],

            "ambiguous_f1":
                metrics["ambiguous"]["f1"],

            "sarcastic_f1":
                metrics["sarcastic"]["f1"],

            "sarcastic_precision":
                metrics["sarcastic"]["precision"],

            "sarcastic_recall":
                metrics["sarcastic"]["recall"],

            "training_seconds":
                training_seconds,

            "mean_latency_ms":
                float(np.mean(timings)),

            "median_latency_ms":
                float(np.median(timings)),

            "p95_latency_ms":
                float(np.percentile(timings, 95)),

            "latency_operation":
                "predict",

            "model_size_mib":
                model_path.stat().st_size / 1024**2,

            "model_file":
                model_path.name,

            "model_sha256":
                sha256(model_path),

            "selected_by_cv":
                candidate == selected_candidate,

            "supports_predict_proba":
                hasattr(model, "predict_proba")
        })

        for label, values in metrics.items():

            test_class_rows.append({

                "candidate": candidate,

                "class": label,

                **values
            })

        for sample_id, actual, predicted in zip(
            test["id"],
            y_test,
            predictions
        ):

            prediction_rows.append({

                "candidate": candidate,

                "id": sample_id,

                "ground_truth": actual,

                "prediction": predicted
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

            RESULTS / (
                f"confusion_matrix_{candidate}.csv"
            )
        )

        print(
            f"Test Macro-F1: {score:.6f}"
        )

        print(
            f"Test Accuracy: {accuracy:.6f}"
        )

        print(
            "Ambiguous F1:",
            f"{metrics['ambiguous']['f1']:.6f}"
        )

        print(
            "Sarcastic F1:",
            f"{metrics['sarcastic']['f1']:.6f}"
        )

        print(
            "Sarcastic recall:",
            f"{metrics['sarcastic']['recall']:.6f}"
        )

        print(
            f"Mean latency: "
            f"{np.mean(timings):.4f} ms"
        )

        print(
            "Model saved:",
            model_path.name
        )

# ============================================================
# Save test results
# ============================================================

test_df = pd.DataFrame(test_rows)

test_class_df = pd.DataFrame(
    test_class_rows
)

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

# ============================================================
# Combine previous and current test results
# ============================================================

previous_test = pd.read_csv(

    PREVIOUS / "test_model_comparison.csv"
)

previous_test["candidate"] = (

    "reply_lr_"
    + previous_test["version"].str.lower()
)

previous_test["architecture"] = "reply_lr"

previous_test["dataset_version"] = (
    previous_test["version"]
)

previous_test["latency_operation"] = (
    "predict_proba"
)

common_columns = [

    "candidate",

    "architecture",

    "dataset_version",

    "training_samples",

    "synthetic_samples",

    "macro_f1",

    "accuracy",

    "non_sarcastic_f1",

    "ambiguous_f1",

    "sarcastic_f1",

    "mean_latency_ms",

    "latency_operation",

    "model_size_mib"
]

overall_test = pd.concat(

    [
        previous_test[common_columns],
        test_df[common_columns]
    ],

    ignore_index=True
)

overall = overall_cv.merge(

    overall_test,

    on=[
        "candidate",
        "architecture",
        "dataset_version"
    ],

    how="inner"
)

overall.to_csv(

    RESULTS / "overall_model_comparison.csv",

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

colors = {

    "reply_lr": "#64748b",

    "context_lr": "#2563eb",

    "context_svm": "#0f766e"
}

# Cross-validation comparison

plot_df = overall.sort_values(
    "mean_macro_f1",
    ascending=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.barh(

    plot_df["candidate"],

    plot_df["mean_macro_f1"],

    color=[
        colors[a]
        for a in plot_df["architecture"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

ax.set_xlabel("Mean CV Macro-F1")

ax.set_title(
    "Model Comparison: Original-Only Validation"
)

ax.set_xlim(0, 1)

fig.tight_layout()

fig.savefig(

    FIGURES / "overall_cv_macro_f1.png",

    dpi=300
)

plt.close(fig)

# Test Macro-F1 comparison

plot_df = overall.sort_values(
    "macro_f1",
    ascending=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.barh(

    plot_df["candidate"],

    plot_df["macro_f1"],

    color=[
        colors[a]
        for a in plot_df["architecture"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

ax.set_xlabel("Test Macro-F1")

ax.set_title(
    "Retrospective Test Performance"
)

ax.set_xlim(0, 1)

fig.tight_layout()

fig.savefig(

    FIGURES / "overall_test_macro_f1.png",

    dpi=300
)

plt.close(fig)

# Sarcastic class performance

plot_df = overall.sort_values(

    "pooled_oof_sarcastic_f1",

    ascending=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.barh(

    plot_df["candidate"],

    plot_df["pooled_oof_sarcastic_f1"],

    color=[
        colors[a]
        for a in plot_df["architecture"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

ax.set_xlabel("Sarcastic F1-score")

ax.set_title(
    "Sarcastic Class: Pooled Validation Predictions"
)

ax.set_xlim(0, 1)

fig.tight_layout()

fig.savefig(

    FIGURES / "overall_cv_sarcastic_f1.png",

    dpi=300
)

plt.close(fig)

# ============================================================
# Final reproducibility summary
# ============================================================

require(
    sha256(TRAIN_PATH) == train_hash,
    "Original training file changed"
)

require(
    sha256(TEST_PATH) == test_hash,
    "Original test file changed"
)

summary = {

    "experiment":
        "context_aware_synthetic_augmentation",

    "new_candidates": 6,

    "total_compared_candidates": 9,

    "architectures":
        ARCHITECTURES,

    "dataset_versions":
        VERSIONS,

    "input_features": [
        "parent_comment",
        "reply"
    ],

    "validation":
        "same_original_only_grouped_folds",

    "selected_candidate":
        selected_candidate,

    "selection_metric":
        "mean_cv_macro_f1",

    "original_train_unchanged":
        True,

    "original_test_unchanged":
        True,

    "human_verification_completed":
        False,

    "test_evaluation":
        "retrospective",

    "test_sarcastic_support":
        int(np.sum(y_test == "sarcastic")),

    "confidence_calibrated":
        False,

    "deployed_latency_measured":
        False,

    "limitations": [

        "Synthetic labels are not independently verified",

        "Only six original sarcastic training samples",

        "Only two sarcastic test samples",

        "Original test errors were previously examined",

        "SVM requires calibration for probability output",

        "Previous and current latency operations differ"
    ]
}

with open(

    RESULTS / "experiment_summary.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

# ============================================================
# Print final comparison
# ============================================================

print("\n" + "=" * 90)
print("OVERALL MODEL COMPARISON")
print("=" * 90)

print(

    overall[[
        "rank",
        "candidate",
        "training_samples",
        "mean_macro_f1",
        "pooled_oof_sarcastic_f1",
        "macro_f1",
        "accuracy",
        "ambiguous_f1",
        "sarcastic_f1"
    ]].to_string(index=False)
)

print(
    "\nCurrent best CV candidate:",
    selected_candidate
)

print(
    "Original train/test files unchanged."
)

print(
    "Existing deployment model preserved."
)

print(
    "Human verification remains pending."
)

print(
    "\nResults directory:",
    RESULTS
)

print(
    "\nCONTEXT-AWARE TRAINING COMPLETED SUCCESSFULLY"
)
