
"""
SarcasmLens - Phase 3
Candidate benchmarking and deployment model comparison.

Candidates:
1. Jayden Run 1: Reply-only TF-IDF + Logistic Regression.
2. Jayden Run 2: Context and metadata + Logistic Regression.
3. Phase 2a: Context/reply TF-IDF + Logistic Regression.

Original architectures and hyperparameters are preserved.
"""

import csv
import gc
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from threadpoolctl import threadpool_limits

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

RESULTS_DIR = ROOT / "results" / "benchmark"
FIGURES_DIR = RESULTS_DIR / "figures"

COMPETITION_DIR = ROOT / "competition" / "reproduced"

BASELINE_DIR = ROOT / "baselines" / "reproduced"

LEADERBOARD_PATH = (
    ROOT / "results" / "llm" / "final_leaderboard.csv"
)

for directory in [
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. CONFIGURATION
# ============================================================

SEED = 42

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

WARMUP_RUNS = 10
LATENCY_REPEATS = 3
TRAINING_REPEATS = 3

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# ============================================================
# 3. DATA LOADING
# ============================================================

def read_rows(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        return list(csv.DictReader(file))


train_rows = read_rows(
    DATA_DIR / "train.csv"
)

test_rows = read_rows(
    DATA_DIR / "test.csv"
)

train_df = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={"id": str},
)

test_df = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype={"id": str},
)

train_ids = [
    row["id"] for row in train_rows
]

test_ids = [
    row["id"] for row in test_rows
]

assert len(train_rows) == 640
assert len(test_rows) == 160

assert len(set(train_ids)) == 640
assert len(set(test_ids)) == 160

assert set(train_ids).isdisjoint(test_ids)

y_train = np.array([
    row["ground_truth"]
    for row in train_rows
])

assert set(y_train) == set(LABELS)

print("=" * 75)
print("SARCASMLENS CANDIDATE BENCHMARK")
print("=" * 75)

print("Training samples:", len(train_rows))
print("Testing samples:", len(test_rows))

print("\nTraining distribution:")

print(
    pd.Series(y_train)
    .value_counts()
    .reindex(LABELS, fill_value=0)
    .to_string()
)

# ============================================================
# 4. FEATURE PREPARATION
# ============================================================

def jayden_features(rows):

    fields = [
        "reply",
        "parent_comment",
        "platform",
        "language_mix",
    ]

    return np.array([
        [
            row[field].strip()
            for field in fields
        ]
        for row in rows
    ], dtype=object)


def phase2a_features(df):

    return (
        "CONTEXT: "
        + df["parent_comment"].fillna("").astype(str)
        + " REPLY: "
        + df["reply"].fillna("").astype(str)
    ).to_numpy()


X_jayden_train = jayden_features(
    train_rows
)

X_jayden_test = jayden_features(
    test_rows
)

X_phase2a_train = phase2a_features(
    train_df
)

X_phase2a_test = phase2a_features(
    test_df
)

assert train_df["id"].tolist() == train_ids
assert test_df["id"].tolist() == test_ids

# ============================================================
# 5. ORIGINAL JAYDEN ARCHITECTURES
# ============================================================

def jayden_text_features(context=False):

    parts = [
        (
            "reply_words",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
            ),
            0,
        ),
        (
            "reply_chars",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                min_df=2,
                max_features=35000,
                sublinear_tf=True,
            ),
            0,
        ),
    ]

    if context:

        parts.extend([
            (
                "parent_words",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                ),
                1,
            ),
            (
                "metadata",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                [2, 3],
            ),
        ])

    weights = (
        {
            "parent_words": 0.5,
            "metadata": 0.25,
        }
        if context
        else {}
    )

    return ColumnTransformer(
        parts,
        transformer_weights=weights,
    )


def build_jayden_run1():

    return make_pipeline(
        jayden_text_features(context=False),
        LogisticRegression(
            C=2,
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
    )


def build_jayden_run2():

    return make_pipeline(
        jayden_text_features(context=True),
        LogisticRegression(
            C=2,
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
    )

# ============================================================
# 6. ORIGINAL PHASE 2A ARCHITECTURE
# ============================================================

def build_phase2a():

    return Pipeline([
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
                class_weight="balanced",
                max_iter=2000,
                random_state=SEED,
            ),
        ),
    ])

# ============================================================
# 7. CANDIDATE CONFIGURATION
# ============================================================

CANDIDATES = [
    {
        "model_id": "jayden_run1",
        "model_name": "Jayden - Run 1",
        "architecture":
            "Reply word/character TF-IDF + LR",
        "input":
            "Reply only",
        "uses_context": False,
        "build": build_jayden_run1,
        "X_train": X_jayden_train,
        "X_test": X_jayden_test,
        "reference": (
            COMPETITION_DIR
            / "jayden_run1_submission.csv"
        ),
    },
    {
        "model_id": "jayden_run2",
        "model_name": "Jayden - Run 2",
        "architecture":
            "Reply/context/metadata TF-IDF + LR",
        "input":
            "Parent + reply + metadata",
        "uses_context": True,
        "build": build_jayden_run2,
        "X_train": X_jayden_train,
        "X_test": X_jayden_test,
        "reference": (
            COMPETITION_DIR
            / "jayden_run2_submission.csv"
        ),
    },
    {
        "model_id": "phase2a_tfidf_logreg",
        "model_name": "Phase 2a ML baseline",
        "architecture":
            "Context/reply character TF-IDF + LR",
        "input":
            "Parent + reply",
        "uses_context": True,
        "build": build_phase2a,
        "X_train": X_phase2a_train,
        "X_test": X_phase2a_test,
        "reference": (
            BASELINE_DIR
            / "baseline_tfidf_logreg.csv"
        ),
    },
]

# ============================================================
# 8. REFERENCE PREDICTION VERIFICATION
# ============================================================

def verify_predictions(
    predictions,
    reference_path,
):

    reference = pd.read_csv(
        reference_path,
        dtype={"id": str},
    )

    assert reference["id"].is_unique
    assert len(reference) == len(test_ids)

    assert set(reference["id"]) == set(test_ids)

    reference = (
        reference.set_index("id")
        .loc[test_ids, "ground_truth"]
        .to_numpy()
    )

    matches = int(
        np.sum(predictions == reference)
    )

    if matches != len(test_ids):

        raise ValueError(
            f"Prediction mismatch for {reference_path.name}: "
            f"{matches}/{len(test_ids)} matched"
        )

    return matches

# ============================================================
# 9. BENCHMARK FUNCTION
# ============================================================

def benchmark_candidate(candidate):

    model_id = candidate["model_id"]

    print("\n" + "=" * 75)
    print(candidate["model_name"])
    print("=" * 75)

    X_train = candidate["X_train"]
    X_test = candidate["X_test"]

    training_times = []

    # Train on the original training set only.
    # Use one numerical computation thread for consistency.

    with threadpool_limits(limits=1):

        for repeat in range(TRAINING_REPEATS):

            gc.collect()

            model = candidate["build"]()

            start = time.perf_counter()

            model.fit(X_train, y_train)

            elapsed = (
                time.perf_counter() - start
            )

            training_times.append(elapsed)

            print(
                f"Training repeat {repeat + 1}: "
                f"{elapsed:.4f} seconds"
            )

        predictions = model.predict(X_test)

        assert set(predictions).issubset(LABELS)

        matches = verify_predictions(
            predictions,
            candidate["reference"],
        )

        print(
            f"[PASS] Reference predictions: "
            f"{matches}/160 matched"
        )

        # Save complete fitted pipeline.

        model_path = (
            MODELS_DIR / f"{model_id}.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3,
        )

        model_size_mib = (
            model_path.stat().st_size
            / (1024 ** 2)
        )

        # Measure loading time.

        start = time.perf_counter()

        loaded_model = joblib.load(model_path)

        load_time_ms = (
            time.perf_counter() - start
        ) * 1000

        reloaded_predictions = (
            loaded_model.predict(X_test)
        )

        assert np.array_equal(
            predictions,
            reloaded_predictions,
        )

        print(
            "[PASS] Serialized model predictions "
            "match original predictions"
        )

        # Confirm predict_proba supports confidence output.

        probabilities = loaded_model.predict_proba(
            X_test
        )

        assert probabilities.shape == (160, 3)

        assert np.isfinite(probabilities).all()

        assert np.allclose(
            probabilities.sum(axis=1),
            1.0,
        )

        assert set(loaded_model.classes_) == set(LABELS)

        # Warm-up runs excluded from measurements.

        for i in range(WARMUP_RUNS):

            loaded_model.predict_proba(
                X_test[i:i + 1]
            )

        # Measure single-sample inference.
        # Includes TF-IDF transformation and classification.
        # Excludes input formatting and network overhead.

        latency_rows = []

        for repeat in range(LATENCY_REPEATS):

            for i in range(len(X_test)):

                sample = X_test[i:i + 1]

                start = time.perf_counter_ns()

                loaded_model.predict_proba(sample)

                elapsed_ms = (
                    time.perf_counter_ns() - start
                ) / 1_000_000

                latency_rows.append({
                    "model_id": model_id,
                    "repeat": repeat + 1,
                    "sample_index": i,
                    "latency_ms": elapsed_ms,
                })

    latency_df = pd.DataFrame(
        latency_rows
    )

    latency_values = (
        latency_df["latency_ms"]
        .to_numpy(dtype=float)
    )

    # Inspect fitted feature dimensions.

    if model_id.startswith("jayden"):

        feature_count = len(
            loaded_model
            .named_steps["columntransformer"]
            .get_feature_names_out()
        )

    else:

        feature_count = len(
            loaded_model
            .named_steps["tfidf"]
            .vocabulary_
        )

    result = {
        "model_id": model_id,
        "model_name": candidate["model_name"],
        "architecture": candidate["architecture"],
        "input": candidate["input"],
        "uses_context": candidate["uses_context"],
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_count": feature_count,
        "training_time_mean_s": float(
            np.mean(training_times)
        ),
        "training_time_std_s": float(
            np.std(training_times)
        ),
        "model_size_mib": float(model_size_mib),
        "model_load_time_ms": float(load_time_ms),
        "latency_measurements": len(latency_values),
        "latency_mean_ms": float(
            np.mean(latency_values)
        ),
        "latency_median_ms": float(
            np.median(latency_values)
        ),
        "latency_std_ms": float(
            np.std(latency_values)
        ),
        "latency_p95_ms": float(
            np.percentile(latency_values, 95)
        ),
        "latency_min_ms": float(
            np.min(latency_values)
        ),
        "latency_max_ms": float(
            np.max(latency_values)
        ),
        "reference_matches": matches,
        "reference_match_rate": matches / len(test_ids),
        "cpu_compatible": True,
        "gpu_required": False,
        "paid_api_required": False,
        "confidence_supported": True,
        "model_file": model_path.name,
    }

    print(
        f"Feature count: {feature_count:,}"
    )

    print(
        f"Model size: {model_size_mib:.4f} MiB"
    )

    print(
        f"Mean inference: "
        f"{result['latency_mean_ms']:.4f} ms"
    )

    print(
        f"Median inference: "
        f"{result['latency_median_ms']:.4f} ms"
    )

    print(
        f"P95 inference: "
        f"{result['latency_p95_ms']:.4f} ms"
    )

    print(
        f"[PASS] Saved model: {model_path}"
    )

    return result, latency_df, predictions

# ============================================================
# 10. RUN BENCHMARKS
# ============================================================

benchmark_rows = []
all_latency = []
all_predictions = {}

for candidate in CANDIDATES:

    result, latency_df, predictions = (
        benchmark_candidate(candidate)
    )

    benchmark_rows.append(result)
    all_latency.append(latency_df)

    all_predictions[
        candidate["model_id"]
    ] = predictions

benchmark_df = pd.DataFrame(
    benchmark_rows
)

latency_df = pd.concat(
    all_latency,
    ignore_index=True,
)

assert len(latency_df) == (
    len(CANDIDATES)
    * LATENCY_REPEATS
    * len(test_ids)
)

# ============================================================
# 11. LOAD GROUND TRUTH AFTER TRAINING
# ============================================================

solution = pd.read_csv(
    DATA_DIR / "solution.csv",
    dtype={"id": str},
)

assert solution["id"].is_unique

assert set(solution["id"]) == set(test_ids)

solution = (
    solution.set_index("id")
    .loc[test_ids]
)

y_test = solution[
    "ground_truth"
].to_numpy()

assert set(y_test) == set(LABELS)

performance_rows = []
class_rows = []

for model_id, predictions in all_predictions.items():

    performance_rows.append({
        "model_id": model_id,
        "full_macro_f1": f1_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "macro_precision": precision_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),
    })

    for label in LABELS:

        class_rows.append({
            "model_id": model_id,
            "class": label,
            "precision": precision_score(
                y_test,
                predictions,
                labels=[label],
                average="macro",
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                labels=[label],
                average="macro",
                zero_division=0,
            ),
            "f1": f1_score(
                y_test,
                predictions,
                labels=[label],
                average="macro",
                zero_division=0,
            ),
            "support": int(
                np.sum(y_test == label)
            ),
            "predicted_count": int(
                np.sum(predictions == label)
            ),
        })

performance_df = pd.DataFrame(
    performance_rows
)

per_class_df = pd.DataFrame(
    class_rows
)

benchmark_df = benchmark_df.merge(
    performance_df,
    on="model_id",
    validate="one_to_one",
)

# ============================================================
# 12. VERIFY AGAINST FINAL LEADERBOARD
# ============================================================

leaderboard = pd.read_csv(
    LEADERBOARD_PATH
)

for _, row in benchmark_df.iterrows():

    reference = leaderboard.loc[
        leaderboard["model_id"] == row["model_id"]
    ]

    assert len(reference) == 1

    reference = reference.iloc[0]

    assert np.isclose(
        row["full_macro_f1"],
        reference["full_macro_f1"],
        atol=1e-6,
        rtol=0,
    )

    assert np.isclose(
        row["accuracy"],
        reference["accuracy"],
        atol=1e-6,
        rtol=0,
    )

    print(
        f"[PASS] Leaderboard score verified: "
        f"{row['model_id']}"
    )

benchmark_df = benchmark_df.sort_values(
    "full_macro_f1",
    ascending=False,
).reset_index(drop=True)

benchmark_df.insert(
    0,
    "rank",
    benchmark_df["full_macro_f1"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int),
)

# ============================================================
# 13. SAVE RESULTS
# ============================================================

benchmark_df.to_csv(
    RESULTS_DIR / "candidate_benchmark.csv",
    index=False,
)

latency_df.to_csv(
    RESULTS_DIR / "latency_measurements.csv",
    index=False,
)

per_class_df.to_csv(
    RESULTS_DIR / "candidate_per_class_metrics.csv",
    index=False,
)

comparison_columns = [
    "rank",
    "model_name",
    "full_macro_f1",
    "accuracy",
    "latency_mean_ms",
    "latency_p95_ms",
    "model_size_mib",
    "training_time_mean_s",
    "uses_context",
    "cpu_compatible",
    "paid_api_required",
]

benchmark_df[
    comparison_columns
].to_csv(
    RESULTS_DIR / "deployment_comparison.csv",
    index=False,
)

print("\n" + "=" * 75)
print("FINAL CANDIDATE COMPARISON")
print("=" * 75)

print(
    benchmark_df[
        comparison_columns
    ].round(6).to_string(index=False)
)

print("\nPer-class F1 scores:")

print(
    per_class_df.pivot(
        index="model_id",
        columns="class",
        values="f1",
    ).round(6).to_string()
)

# ============================================================
# 14. FIGURES
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def bar_figure(
    column,
    xlabel,
    title,
    filename,
    fmt,
):

    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )

    bars = ax.barh(
        benchmark_df["model_name"],
        benchmark_df[column],
        color=[
            "#4477AA",
            "#66AACC",
            "#999999",
        ],
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        fmt=fmt,
        padding=5,
    )

    ax.set_xlabel(xlabel)
    ax.set_title(title)

    maximum = benchmark_df[column].max()

    ax.set_xlim(
        0,
        maximum * 1.25,
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    save_figure(fig, filename)


bar_figure(
    "full_macro_f1",
    "Macro-F1",
    "Candidate Predictive Performance",
    "candidate_macro_f1.png",
    "%.4f",
)

bar_figure(
    "latency_mean_ms",
    "Mean inference latency (ms)",
    "Single-Sample CPU Inference",
    "candidate_latency.png",
    "%.3f",
)

bar_figure(
    "model_size_mib",
    "Serialized model size (MiB)",
    "Deployment Model Size",
    "candidate_model_size.png",
    "%.3f",
)

bar_figure(
    "training_time_mean_s",
    "Mean training time (seconds)",
    "Candidate Training Time",
    "candidate_training_time.png",
    "%.3f",
)

# Accuracy-speed trade-off.

fig, ax = plt.subplots(
    figsize=(8, 5.5)
)

for _, row in benchmark_df.iterrows():

    ax.scatter(
        row["latency_mean_ms"],
        row["full_macro_f1"],
        s=100,
    )

    ax.annotate(
        row["model_name"],
        (
            row["latency_mean_ms"],
            row["full_macro_f1"],
        ),
        xytext=(8, 8),
        textcoords="offset points",
    )

ax.set_xlabel(
    "Mean inference latency (ms)"
)

ax.set_ylabel("Macro-F1")

ax.set_title(
    "Predictive Performance vs. Inference Latency"
)

ax.grid(alpha=0.2)

ax.margins(x=0.30, y=0.20)

ax.spines[
    ["top", "right"]
].set_visible(False)

save_figure(
    fig,
    "performance_latency_tradeoff.png",
)

# ============================================================
# 15. BENCHMARK ENVIRONMENT
# ============================================================

environment = {
    "operating_system": platform.system(),
    "platform": platform.platform(),
    "processor": platform.processor(),
    "machine": platform.machine(),
    "python_version": platform.python_version(),
    "scikit_learn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "joblib_version": joblib.__version__,
    "benchmark_device": "CPU",
    "numerical_threads": 1,
    "warmup_runs": WARMUP_RUNS,
    "training_repeats": TRAINING_REPEATS,
    "latency_repeats": LATENCY_REPEATS,
    "latency_measurements_per_model": (
        LATENCY_REPEATS * len(test_ids)
    ),
    "latency_operation": "predict_proba",
    "latency_batch_size": 1,
    "includes_tfidf_transformation": True,
    "includes_input_formatting": False,
    "includes_network_latency": False,
    "model_compression": 3,
    "benchmark_location": "Local computer",
}

with (
    RESULTS_DIR / "benchmark_environment.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        environment,
        file,
        indent=4,
    )

# ============================================================
# 16. SUMMARY
# ============================================================

best_f1 = benchmark_df.loc[
    benchmark_df["full_macro_f1"].idxmax()
]

fastest = benchmark_df.loc[
    benchmark_df["latency_mean_ms"].idxmin()
]

smallest = benchmark_df.loc[
    benchmark_df["model_size_mib"].idxmin()
]

summary = {
    "candidates_compared": len(CANDIDATES),
    "training_samples": len(train_rows),
    "test_samples": len(test_rows),
    "all_reference_predictions_matched": bool(
        (
            benchmark_df["reference_matches"]
            == len(test_ids)
        ).all()
    ),
    "best_macro_f1_model": best_f1["model_id"],
    "best_macro_f1": float(
        best_f1["full_macro_f1"]
    ),
    "fastest_model": fastest["model_id"],
    "fastest_mean_latency_ms": float(
        fastest["latency_mean_ms"]
    ),
    "smallest_model": smallest["model_id"],
    "smallest_model_size_mib": float(
        smallest["model_size_mib"]
    ),
    "all_cpu_compatible": True,
    "paid_api_required": False,
    "data_augmentation_used": False,
    "final_model_selection": "Pending review",
    "deployed_latency_status": "Pending",
}

with (
    RESULTS_DIR / "benchmark_summary.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4,
    )

print("\n" + "=" * 75)
print("BENCHMARK COMPLETED")
print("=" * 75)

print(json.dumps(summary, indent=4))

print("\nResults:", RESULTS_DIR)
print("Figures:", FIGURES_DIR)
print("Models:", MODELS_DIR)

print("\n[PASS] Three candidates benchmarked")
print("[PASS] Reference predictions verified")
print("[PASS] Serialized models validated")
print("[PASS] CPU inference measured")
print("[PASS] No paid API required")
print("[PASS] Original dataset preserved")
