import argparse
import gc
import hashlib
import json
import os
import re
import time
import html
import unicodedata
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import joblib
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from threadpoolctl import threadpool_limits

# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--encoder",
    choices=["mbert", "xlmr", "all"],
    default="all"
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=16
)

parser.add_argument(
    "--max-length",
    type=int,
    default=128
)

parser.add_argument(
    "--threads",
    type=int,
    default=8
)

args = parser.parse_args()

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

CONTEXT_RESULTS = (
    ROOT / "results" / "context_models"
)

RESULTS = (
    ROOT / "results" / "transformer_models"
)

PRIVATE = RESULTS / "private"
CACHE = PRIVATE / "embedding_cache"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

for directory in [
    RESULTS,
    PRIVATE,
    CACHE,
    FIGURES,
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

CLASSIFIERS = ["lr", "svm"]

ENCODERS = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "FacebookAI/xlm-roberta-base"
}

if args.encoder == "all":
    selected_encoders = list(ENCODERS)
else:
    selected_encoders = [args.encoder]

DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.set_num_threads(
    max(1, args.threads)
)

# ============================================================
# Helpers
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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


def save_json(path, content):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            content,
            f,
            indent=4,
            ensure_ascii=False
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

require(len(test) == 160, "Invalid test size")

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
        f"Invalid size: {version}"
    )

    require(
        not df["id"].duplicated().any(),
        f"Duplicate IDs: {version}"
    )

    require(
        not df["id"].isin(test_ids).any(),
        f"Test ID leakage: {version}"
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
        synthetic[version]["id"]
        .isin(synthetic_ids).all(),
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

require(
    len(synthetic["V2"]) == 194,
    "Invalid V2 synthetic count"
)

require(
    len(synthetic["V3"]) == 288,
    "Invalid V3 synthetic count"
)

require(
    set(train_v2["id"]).issubset(
        set(train_v3["id"])
    ),
    "V2 is not contained in V3"
)

# ============================================================
# Reuse original validation folds
# ============================================================

fold_assignments = load_csv(
    PREVIOUS / "validation_fold_assignments.csv"
)

require(
    not fold_assignments["id"].duplicated().any(),
    "Duplicate fold assignments"
)

require(
    set(fold_assignments["id"]) == original_ids,
    "Fold assignment mismatch"
)

fold_map = fold_assignments.set_index(
    "id"
)["validation_fold"].astype(int)

require(
    set(fold_map) == {1, 2, 3},
    "Invalid validation folds"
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
        f"Parent leakage: fold {fold}"
    )

    require(
        set(labels(train.iloc[tr_idx])) == set(LABELS),
        f"Missing training class: fold {fold}"
    )

    require(
        set(labels(train.iloc[va_idx])) == set(LABELS),
        f"Missing validation class: fold {fold}"
    )

    folds.append(
        (tr_idx, va_idx)
    )

# ============================================================
# Prepare unique training texts
# ============================================================

# V3 contains all original and synthetic training samples.
# Test embeddings will be extracted separately.

TEXT_COLUMNS = [
    "id",
    "parent_comment",
    "reply"
]

embedding_train = train_v3[
    TEXT_COLUMNS
].copy()

embedding_test = test[
    TEXT_COLUMNS
].copy()

train_index = {
    sample_id: i

    for i, sample_id in enumerate(
        embedding_train["id"]
    )
}

# ============================================================
# Embedding extraction
# ============================================================

def mean_pooling(hidden, attention_mask):

    mask = attention_mask.unsqueeze(-1)

    mask = mask.to(
        hidden.dtype
    )

    summed = (
        hidden * mask
    ).sum(dim=1)

    counts = mask.sum(
        dim=1
    ).clamp(min=1e-9)

    return summed / counts


def cache_fingerprint(df, model_name, revision):

    content = {

        "model": model_name,

        "revision": revision,

        "max_length": args.max_length,

        "pooling": "attention_masked_mean",

        "input": "parent_reply_pair",

        "rows": df[
            TEXT_COLUMNS
        ].to_dict(orient="records")
    }

    serialized = json.dumps(
        content,
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def encode_batch(tokenizer, encoder, parents, replies):

    tokens = tokenizer(

        parents,

        replies,

        padding=True,

        truncation=True,

        max_length=args.max_length,

        return_tensors="pt"
    )

    tokens = {
        key: value.to(DEVICE)

        for key, value in tokens.items()
    }

    with torch.inference_mode():

        output = encoder(**tokens)

        embeddings = mean_pooling(

            output.last_hidden_state,

            tokens["attention_mask"]
        )

    return embeddings.cpu().numpy().astype(
        np.float32
    )


def extract_embeddings(
    df,
    encoder_key,
    model_name,
    revision,
    tokenizer,
    encoder,
    split
):

    fingerprint = cache_fingerprint(
        df,
        model_name,
        revision
    )

    cache_path = CACHE / (
        f"{encoder_key}_{split}_"
        f"{fingerprint[:16]}.npy"
    )

    if cache_path.exists():

        embeddings = np.load(
            cache_path,
            allow_pickle=False
        )

        require(
            embeddings.shape == (
                len(df),
                encoder.config.hidden_size
            ),
            "Invalid cached embedding shape"
        )

        require(
            np.isfinite(embeddings).all(),
            "Invalid cached embeddings"
        )

        print(
            f"Loaded cached {split} embeddings:",
            embeddings.shape
        )

        return embeddings, 0.0

    print(
        f"\nExtracting {split} embeddings "
        f"for {encoder_key}..."
    )

    batches = []

    start = time.perf_counter()

    for i in range(
        0,
        len(df),
        args.batch_size
    ):

        batch = df.iloc[
            i:i + args.batch_size
        ]

        embeddings = encode_batch(

            tokenizer,

            encoder,

            batch["parent_comment"]
            .str.strip().tolist(),

            batch["reply"]
            .str.strip().tolist()
        )

        batches.append(
            embeddings
        )

        completed = min(
            i + args.batch_size,
            len(df)
        )

        elapsed = (
            time.perf_counter() - start
        )

        print(
            f"\rProcessed {completed}/{len(df)} "
            f"| {elapsed:.1f} seconds",
            end="",
            flush=True
        )

    print()

    embeddings = np.concatenate(
        batches,
        axis=0
    )

    require(
        np.isfinite(embeddings).all(),
        "Non-finite embeddings detected"
    )

    np.save(
        cache_path,
        embeddings,
        allow_pickle=False
    )

    elapsed = (
        time.perf_counter() - start
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    print(
        "Embedding extraction time:",
        round(elapsed, 2),
        "seconds"
    )

    return embeddings, elapsed


def get_features(df, embeddings):

    indices = [
        train_index[sample_id]

        for sample_id in df["id"]
    ]

    return embeddings[indices]


# ============================================================
# Classifier architectures
# ============================================================

def build_classifier(classifier_type):

    if classifier_type == "lr":

        classifier = LogisticRegression(

            C=1.0,

            class_weight="balanced",

            max_iter=3000,

            random_state=SEED
        )

    elif classifier_type == "svm":

        classifier = LinearSVC(

            C=1.0,

            class_weight="balanced",

            max_iter=10000,

            random_state=SEED
        )

    else:

        raise ValueError(
            classifier_type
        )

    return Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            classifier
        )
    ])


# ============================================================
# Cross-validation per encoder
# ============================================================

def run_cv(encoder_key, train_embeddings):

    cv_rows = []
    class_rows = []
    oof_rows = []

    for classifier_type in CLASSIFIERS:

        for version in VERSIONS:

            candidate = (
                f"{encoder_key}_"
                f"{classifier_type}_"
                f"{version.lower()}"
            )

            print("\n" + "=" * 70)
            print("CROSS-VALIDATION:", candidate)
            print("=" * 70)

            for fold, (tr_idx, va_idx) in enumerate(
                folds,
                start=1
            ):

                real_train = train.iloc[
                    tr_idx
                ].copy()

                real_val = train.iloc[
                    va_idx
                ].copy()

                val_parents = set(
                    real_val["parent_comment"]
                    .map(normalize)
                )

                val_replies = set(
                    real_val["reply"]
                    .map(normalize)
                )

                aug = synthetic[
                    version
                ].copy()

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
                    not fold_train["id"]
                    .isin(real_val["id"]).any(),
                    "Validation ID leakage"
                )

                require(
                    not real_val["id"]
                    .isin(synthetic_ids).any(),
                    "Synthetic validation contamination"
                )

                X_train = get_features(
                    fold_train,
                    train_embeddings
                )

                X_val = get_features(
                    real_val,
                    train_embeddings
                )

                y_train = labels(fold_train)
                y_val = labels(real_val)

                model = build_classifier(
                    classifier_type
                )

                with threadpool_limits(limits=1):

                    start = time.perf_counter()

                    model.fit(
                        X_train,
                        y_train
                    )

                    training_seconds = (
                        time.perf_counter() - start
                    )

                    predictions = model.predict(
                        X_val
                    )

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

                    "encoder": encoder_key,

                    "classifier": classifier_type,

                    "dataset_version": version,

                    "fold": fold,

                    "original_training_samples":
                        len(real_train),

                    "synthetic_training_samples":
                        len(aug),

                    "synthetic_excluded":
                        len(synthetic[version]) - len(aug),

                    "validation_samples":
                        len(real_val),

                    "macro_f1": score,

                    "accuracy": accuracy,

                    "sarcastic_f1":
                        metrics["sarcastic"]["f1"],

                    "ambiguous_f1":
                        metrics["ambiguous"]["f1"],

                    "training_seconds":
                        training_seconds
                })

                for label, values in metrics.items():

                    class_rows.append({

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

    cv_df = pd.DataFrame(cv_rows)
    class_df = pd.DataFrame(class_rows)
    oof_df = pd.DataFrame(oof_rows)

    cv_df.to_csv(
        RESULTS / f"{encoder_key}_cv_folds.csv",
        index=False
    )

    class_df.to_csv(
        RESULTS / f"{encoder_key}_cv_per_class.csv",
        index=False
    )

    oof_df.to_csv(
        PRIVATE / f"{encoder_key}_oof_predictions.csv",
        index=False
    )

    summary = cv_df.groupby(

        [
            "candidate",
            "encoder",
            "classifier",
            "dataset_version"
        ],

        sort=False

    ).agg(

        mean_macro_f1=("macro_f1", "mean"),

        std_macro_f1=("macro_f1", "std"),

        mean_accuracy=("accuracy", "mean"),

        mean_sarcastic_f1=("sarcastic_f1", "mean"),

        mean_ambiguous_f1=("ambiguous_f1", "mean")

    ).reset_index()

    pooled_macro = {}
    pooled_sarcastic = {}

    for candidate in summary["candidate"]:

        subset = oof_df[
            oof_df["candidate"] == candidate
        ]

        require(
            len(subset) == len(train)
            and not subset["id"].duplicated().any()
            and set(subset["id"]) == original_ids,
            f"Invalid OOF results: {candidate}"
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

    summary["pooled_oof_macro_f1"] = (
        summary["candidate"].map(pooled_macro)
    )

    summary["pooled_oof_sarcastic_f1"] = (
        summary["candidate"].map(pooled_sarcastic)
    )

    summary = summary.sort_values(

        [
            "mean_macro_f1",
            "pooled_oof_sarcastic_f1"
        ],

        ascending=False

    ).reset_index(drop=True)

    summary.to_csv(
        RESULTS / f"{encoder_key}_cv_summary.csv",
        index=False
    )

    print("\nENCODER CV SUMMARY\n")

    print(
        summary[[
            "candidate",
            "mean_macro_f1",
            "pooled_oof_sarcastic_f1",
            "mean_accuracy"
        ]].to_string(index=False)
    )

    return summary


# ============================================================
# Phase 1: Extract training embeddings and cross-validate
# ============================================================

print("=" * 80)
print("SARCASMLENS MULTILINGUAL TRANSFORMER EXPERIMENT")
print("=" * 80)

print("Device:", DEVICE)
print("Batch size:", args.batch_size)
print("Maximum length:", args.max_length)
print("CPU threads:", torch.get_num_threads())
print("Encoders:", selected_encoders)
print("Validation: Original samples only")
print("Synthetic labels: Pending human verification")

encoder_metadata = {}
training_embeddings = {}

for encoder_key in selected_encoders:

    model_name = ENCODERS[encoder_key]

    print("\n" + "=" * 80)
    print("LOADING ENCODER:", model_name)
    print("=" * 80)

    # Resolve a concrete Hub snapshot before loading either component.
    config_path = Path(hf_hub_download(
        repo_id=model_name,
        filename="config.json",
        revision="main"
    ))
    revision = config_path.parent.name
    require(
        re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
        f"Invalid Hugging Face snapshot revision: {revision}"
    )
    print("Resolved encoder revision:", revision)

    encoder = AutoModel.from_pretrained(
        model_name,
        revision=revision
    ).to(DEVICE)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision
    )
    print("Encoder and tokenizer loaded successfully.")

    embeddings, extraction_seconds = (
        extract_embeddings(

            embedding_train,

            encoder_key,

            model_name,

            revision,

            tokenizer,

            encoder,

            "train"
        )
    )

    training_embeddings[
        encoder_key
    ] = embeddings

    encoder_metadata[encoder_key] = {

        "model_name": model_name,

        "revision": revision,

        "embedding_dimension":
            int(embeddings.shape[1]),

        "max_length": args.max_length,

        "pooling": "attention_masked_mean",

        "input_format": "parent_reply_pair",

        "frozen_encoder": True,

        "parameter_count": int(
            sum(
                p.numel()
                for p in encoder.parameters()
            )
        ),

        "training_embedding_extraction_seconds":
            extraction_seconds
    }

    run_cv(
        encoder_key,
        embeddings
    )

    del encoder
    del tokenizer

    gc.collect()

# ============================================================
# Select using CV before current test evaluation
# ============================================================

previous_cv = pd.read_csv(

    CONTEXT_RESULTS /
    "overall_cv_leaderboard.csv"
)

cv_columns = [

    "candidate",

    "dataset_version",

    "mean_macro_f1",

    "std_macro_f1",

    "mean_accuracy",

    "pooled_oof_macro_f1",

    "pooled_oof_sarcastic_f1"
]

cv_parts = [
    previous_cv[cv_columns]
]

for encoder_key in selected_encoders:

    current = pd.read_csv(

        RESULTS /
        f"{encoder_key}_cv_summary.csv"
    )

    cv_parts.append(
        current[cv_columns]
    )

overall_cv = pd.concat(

    cv_parts,

    ignore_index=True

).sort_values(

    [
        "mean_macro_f1",
        "pooled_oof_sarcastic_f1"
    ],

    ascending=False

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

save_json(

    RESULTS / "cv_selection.json",

    {

        "selected_candidate":
            selected_candidate,

        "selection_metric":
            "mean_cv_macro_f1",

        "secondary_metric":
            "pooled_oof_sarcastic_f1",

        "selected_before_current_test_evaluation":
            True,

        "validation":
            "original_only_grouped_folds",

        "synthetic_human_verified":
            False
    }
)

print("\nOVERALL CV LEADERBOARD\n")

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
    "\nCV-selected candidate:",
    selected_candidate
)

# ============================================================
# Phase 2: Load test labels for retrospective evaluation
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
    "Test solution mismatch"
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

all_test_rows = []
all_class_rows = []
all_predictions = []

# ============================================================
# Final training and evaluation
# ============================================================

for encoder_key in selected_encoders:

    metadata = encoder_metadata[
        encoder_key
    ]

    model_name = metadata[
        "model_name"
    ]

    revision = metadata[
        "revision"
    ]

    print("\n" + "=" * 80)
    print("FINAL EVALUATION:", encoder_key)
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(

        model_name,

        revision=revision
    )

    encoder = AutoModel.from_pretrained(

        model_name,

        revision=revision

    ).to(DEVICE)

    encoder.eval()

    test_embeddings, test_extraction_seconds = (
        extract_embeddings(

            embedding_test,

            encoder_key,

            model_name,

            revision,

            tokenizer,

            encoder,

            "test"
        )
    )

    metadata[
        "test_embedding_extraction_seconds"
    ] = test_extraction_seconds

    train_embeddings = training_embeddings[
        encoder_key
    ]

    # Fixed latency benchmark subset.
    # No labels are used to select these inputs.

    rng = np.random.default_rng(SEED)

    latency_indices = rng.choice(

        len(test),

        size=min(30, len(test)),

        replace=False
    )

    for classifier_type in CLASSIFIERS:

        for version in VERSIONS:

            candidate = (
                f"{encoder_key}_"
                f"{classifier_type}_"
                f"{version.lower()}"
            )

            print("\nFINAL TRAINING:", candidate)

            df = datasets[version]

            X_train = get_features(
                df,
                train_embeddings
            )

            model = build_classifier(
                classifier_type
            )

            with threadpool_limits(limits=1):

                start = time.perf_counter()

                model.fit(
                    X_train,
                    labels(df)
                )

                training_seconds = (
                    time.perf_counter() - start
                )

                predictions = model.predict(
                    test_embeddings
                )

            # ------------------------------------------------
            # End-to-end local inference latency
            # Includes tokenization, encoder and classifier.
            # ------------------------------------------------

            for idx in latency_indices[:3]:

                row = test.iloc[idx]

                emb = encode_batch(

                    tokenizer,

                    encoder,

                    [row["parent_comment"].strip()],

                    [row["reply"].strip()]
                )

                model.predict(emb)

            timings = []

            for idx in latency_indices:

                row = test.iloc[idx]

                start = time.perf_counter_ns()

                emb = encode_batch(

                    tokenizer,

                    encoder,

                    [row["parent_comment"].strip()],

                    [row["reply"].strip()]
                )

                model.predict(emb)

                elapsed_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

                timings.append(elapsed_ms)

            # ------------------------------------------------
            # Save classifier and encoder configuration
            # ------------------------------------------------

            model_path = MODELS / (
                f"sarcasmlens_{candidate}.joblib"
            )

            metadata_path = MODELS / (
                f"sarcasmlens_{candidate}_metadata.json"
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

                    reloaded.predict(
                        test_embeddings
                    ),

                    predictions
                ),

                f"Reload mismatch: {candidate}"
            )

            metrics = class_metrics(
                y_test,
                predictions
            )

            score = macro_f1(
                y_test,
                predictions
            )

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            model_info = {

                "candidate": candidate,

                **metadata,

                "classifier": classifier_type,

                "dataset_version": version,

                "training_samples": len(df),

                "synthetic_samples":
                    len(synthetic[version]),

                "test_samples": len(test),

                "test_macro_f1": score,

                "test_accuracy": accuracy,

                "test_sarcastic_f1":
                    metrics["sarcastic"]["f1"],

                "test_ambiguous_f1":
                    metrics["ambiguous"]["f1"],

                "classifier_file":
                    model_path.name,

                "classifier_sha256":
                    sha256(model_path),

                "supports_predict_proba":
                    hasattr(model, "predict_proba"),

                "confidence_calibrated":
                    False,

                "human_verification_completed":
                    False,

                "test_evaluation":
                    "retrospective",

                "mean_local_latency_ms":
                    float(np.mean(timings)),

                "p95_local_latency_ms":
                    float(np.percentile(timings, 95)),

                "latency_samples":
                    len(timings)
            }

            save_json(
                metadata_path,
                model_info
            )

            all_test_rows.append({

                "candidate": candidate,

                "architecture":
                    f"{encoder_key}_{classifier_type}",

                "dataset_version": version,

                "training_samples": len(df),

                "synthetic_samples":
                    len(synthetic[version]),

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

                "p95_latency_ms":
                    float(np.percentile(timings, 95)),

                "latency_operation":
                    "tokenize_encoder_predict",

                "classifier_size_mib":
                    model_path.stat().st_size / 1024**2,

                "encoder_parameter_count":
                    metadata["parameter_count"],

                "model_file":
                    model_path.name,

                "selected_by_cv":
                    candidate == selected_candidate
            })

            for label, values in metrics.items():

                all_class_rows.append({

                    "candidate": candidate,

                    "class": label,

                    **values
                })

            for sample_id, actual, predicted in zip(

                test["id"],

                y_test,

                predictions
            ):

                all_predictions.append({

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

                RESULTS /
                f"confusion_matrix_{candidate}.csv"
            )

            print(
                f"Test Macro-F1: {score:.6f}"
            )

            print(
                f"Test Accuracy: {accuracy:.6f}"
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
                "Ambiguous F1:",
                f"{metrics['ambiguous']['f1']:.6f}"
            )

            print(
                "Mean end-to-end latency:",
                f"{np.mean(timings):.4f} ms"
            )

            print(
                "Model saved:",
                model_path.name
            )

    del encoder
    del tokenizer

    gc.collect()

# ============================================================
# Save transformer results
# ============================================================

test_df = pd.DataFrame(
    all_test_rows
)

test_class_df = pd.DataFrame(
    all_class_rows
)

test_df.to_csv(

    RESULTS / "transformer_test_comparison.csv",

    index=False
)

test_class_df.to_csv(

    RESULTS / "transformer_test_per_class.csv",

    index=False
)

pd.DataFrame(
    all_predictions
).to_csv(

    PRIVATE / "transformer_test_predictions.csv",

    index=False
)

# ============================================================
# Combine all candidate results
# ============================================================

previous_results = pd.read_csv(

    CONTEXT_RESULTS /
    "overall_model_comparison.csv"
)

comparison_columns = [

    "candidate",

    "training_samples",

    "macro_f1",

    "accuracy",

    "non_sarcastic_f1",

    "ambiguous_f1",

    "sarcastic_f1",

    "mean_latency_ms",

    "latency_operation"
]

combined_test = pd.concat(

    [

        previous_results[
            comparison_columns
        ],

        test_df[
            comparison_columns
        ]
    ],

    ignore_index=True
)

overall = overall_cv.merge(

    combined_test,

    on="candidate",

    how="inner",

    validate="one_to_one"
)

require(
    len(overall) == len(overall_cv),
    "Missing candidate results"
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

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False
})


def plot_comparison(column, xlabel, title, filename):

    plot_df = overall.sort_values(
        column,
        ascending=True
    )

    colors = []

    for candidate in plot_df["candidate"]:

        if candidate.startswith("mbert"):

            colors.append("#2563eb")

        elif candidate.startswith("xlmr"):

            colors.append("#0f766e")

        else:

            colors.append("#64748b")

    fig, ax = plt.subplots(

        figsize=(
            11,
            max(6, len(plot_df) * 0.36)
        )
    )

    bars = ax.barh(

        plot_df["candidate"],

        plot_df[column],

        color=colors
    )

    ax.bar_label(

        bars,

        fmt="%.4f",

        padding=4
    )

    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_xlim(0, 1)

    fig.tight_layout()

    fig.savefig(

        FIGURES / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


plot_comparison(

    "mean_macro_f1",

    "Mean CV Macro-F1",

    "Overall Model Comparison: Grouped Validation",

    "overall_cv_macro_f1.png"
)

plot_comparison(

    "macro_f1",

    "Test Macro-F1",

    "Overall Retrospective Test Performance",

    "overall_test_macro_f1.png"
)

plot_comparison(

    "pooled_oof_sarcastic_f1",

    "Sarcastic F1-score",

    "Sarcastic Class: Original-Only Validation",

    "overall_cv_sarcastic_f1.png"
)

plot_comparison(

    "sarcastic_f1",

    "Sarcastic F1-score",

    "Sarcastic Class: Original Test Dataset",

    "overall_test_sarcastic_f1.png"
)

# ============================================================
# Final checks and summary
# ============================================================

require(

    sha256(TRAIN_PATH) == train_hash,

    "Original training file changed"
)

require(

    sha256(TEST_PATH) == test_hash,

    "Original testing file changed"
)

save_json(

    RESULTS / "experiment_summary.json",

    {

        "experiment":
            "frozen_multilingual_transformers",

        "device": str(DEVICE),

        "batch_size": args.batch_size,

        "max_length": args.max_length,

        "cpu_threads": args.threads,

        "encoders": encoder_metadata,

        "total_candidates": len(overall),

        "new_transformer_candidates": len(test_df),

        "selected_candidate": selected_candidate,

        "selection_metric": "mean_cv_macro_f1",

        "validation":
            "same_original_only_grouped_folds",

        "original_train_unchanged": True,

        "original_test_unchanged": True,

        "human_verification_completed": False,

        "confidence_calibrated": False,

        "deployed_latency_measured": False,

        "test_evaluation": "retrospective",

        "test_sarcastic_support":
            int(np.sum(y_test == "sarcastic")),

        "limitations": [

            "Synthetic labels are not independently verified",

            "Only six original sarcastic training samples",

            "Only two original sarcastic test samples",

            "Frozen embeddings may not capture sarcasm adequately",

            "Original test errors were examined previously",

            "SVM requires probability calibration",

            "Transformer classifier file size excludes encoder weights",

            "Latency operations differ across model families"
        ]
    }
)

print("\n" + "=" * 100)
print("FINAL OVERALL MODEL COMPARISON")
print("=" * 100)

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
        "sarcastic_f1",
        "mean_latency_ms"
    ]].to_string(index=False)
)

print(
    "\nBest CV candidate:",
    selected_candidate
)

print(
    "Total compared candidates:",
    len(overall)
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
    "\nTRANSFORMER TRAINING COMPLETED SUCCESSFULLY"
)
