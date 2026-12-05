
"""
SarcasmLens - Competition Reproduction

Participant: Jayden Farrell
Runs: 1, 2, 3

Original model configurations preserved.
Only dataset paths and output paths adapted.
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "competition" / "reproduced"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

labels = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def read_csv(filename):
    with (DATA_DIR / filename).open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


train = read_csv("train.csv")
test = read_csv("test.csv")
sample = read_csv("sample_submission.csv")


def features(rows):

    fields = [
        "reply",
        "parent_comment",
        "platform",
        "language_mix",
    ]

    return np.array(
        [[r[f].strip() for f in fields] for r in rows],
        dtype=object,
    )


X = features(train)
X_test = features(test)

y = np.array([
    r["ground_truth"] for r in train
])

test_ids = [r["id"] for r in test]
sample_ids = [r["id"] for r in sample]
train_ids = [r["id"] for r in train]

assert len(set(test_ids)) == len(test_ids)
assert len(test_ids) == len(sample_ids) == 160
assert set(test_ids) == set(sample_ids)
assert set(y) == set(labels)

assert len(set(train_ids)) == len(train_ids)
assert set(train_ids).isdisjoint(test_ids)

print("=" * 65)
print("JAYDEN FARRELL - COMPETITION REPRODUCTION")
print("=" * 65)

print("Training samples:", len(train))
print("Testing samples:", len(test))
print("Training labels:", Counter(y))


# ============================================================
# 3. ORIGINAL GROUPED CROSS-VALIDATION
# ============================================================

groups = [
    " ".join(parent.casefold().split()) or f"empty-{i}"
    for i, parent in enumerate(X[:, 1])
]

for split_seed in range(SEED, SEED + 200):

    splitter = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=split_seed,
    )

    folds = list(
        splitter.split(X, y, groups)
    )

    if all(
        set(y[fit]) == set(y[dev]) == set(labels)
        for fit, dev in folds
    ):
        break

else:
    raise ValueError(
        "Could not build folds containing all three labels."
    )

print("\nSelected split seed:", split_seed)

scores = {}

for i, (_, dev) in enumerate(folds, 1):
    print(f"Fold {i}:", Counter(y[dev]))


# ============================================================
# 4. MAJORITY BASELINE
# ============================================================

majority = np.empty_like(y)

for fit, dev in folds:

    majority[dev] = (
        Counter(y[fit]).most_common(1)[0][0]
    )

majority_score = f1_score(
    y,
    majority,
    labels=labels,
    average="macro",
)

print(
    "\nMajority baseline macro F1:",
    majority_score,
)


# ============================================================
# 5. ORIGINAL FEATURE EXTRACTION
# ============================================================

def text_features(context=False):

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
                    handle_unknown="ignore",
                ),
                [2, 3],
            ),
        ])

    weights = (
        {
            "parent_words": 0.5,
            "metadata": 0.25,
        }
        if context else {}
    )

    return ColumnTransformer(
        parts,
        transformer_weights=weights,
    )


# ============================================================
# 6. ORIGINAL MODEL EVALUATION
# ============================================================

def evaluate(run, description, build, neural=False):

    print("\n" + "=" * 65)
    print(run.upper())
    print(description)
    print("=" * 65)

    def fit_model(indices):

        model = build()

        options = {}

        if neural:

            weights = np.sqrt(
                compute_sample_weight(
                    "balanced",
                    y[indices],
                )
            )

            options["mlpclassifier__sample_weight"] = (
                weights / weights.mean()
            )

        model.fit(
            X[indices],
            y[indices],
            **options,
        )

        return model

    held_out = np.empty_like(y)

    with threadpool_limits(limits=1):

        for fold_number, (fit, dev) in enumerate(
            folds, 1
        ):

            print(f"Training fold {fold_number}/3...")

            held_out[dev] = (
                fit_model(fit).predict(X[dev])
            )

        print("Training final model on all training samples...")

        predictions = (
            fit_model(np.arange(len(y)))
            .predict(X_test)
        )

    score = f1_score(
        y,
        held_out,
        labels=labels,
        average="macro",
    )

    scores[run] = score

    print(
        classification_report(
            y,
            held_out,
            labels=labels,
            digits=3,
            zero_division=0,
        )
    )

    by_id = dict(
        zip(test_ids, predictions, strict=True)
    )

    assert set(predictions) <= set(labels)

    path = OUTPUT_DIR / f"jayden_{run}_submission.csv"

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "id",
            "ground_truth",
        ])

        writer.writerows(
            (key, by_id[key])
            for key in sample_ids
        )

    print(f"Development Macro-F1: {score:.6f}")
    print("Test prediction distribution:", Counter(predictions))
    print("Saved:", path)


# ============================================================
# 7. RUN 1 AND RUN 2 - LOGISTIC REGRESSION
# ============================================================

def linear(context=False):

    return make_pipeline(
        text_features(context),
        LogisticRegression(
            C=2,
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
    )


evaluate(
    "run1",
    "Reply word and character TF-IDF + balanced LR",
    linear,
)


evaluate(
    "run2",
    "Reply + parent + metadata + balanced LR",
    lambda: linear(context=True),
)


# ============================================================
# 8. RUN 3 - NEURAL NETWORK
# ============================================================

def neural_model():

    return make_pipeline(
        text_features(context=True),

        TruncatedSVD(
            n_components=64,
            random_state=SEED,
        ),

        StandardScaler(),

        MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=0.05,
            batch_size=32,
            max_iter=180,
            random_state=SEED,
        ),
    )


evaluate(
    "run3",
    "Context TF-IDF + SVD + weighted 32-unit MLP",
    neural_model,
    neural=True,
)


# ============================================================
# 9. SAVE DEVELOPMENT RESULTS
# ============================================================

summary_path = OUTPUT_DIR / "jayden_dev_scores.csv"

with summary_path.open(
    "w",
    encoding="utf-8",
    newline="",
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "participant",
        "run",
        "dev_macro_f1",
    ])

    for run, score in scores.items():

        writer.writerow([
            "Jayden Farrell",
            run,
            score,
        ])


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("JAYDEN REPRODUCTION COMPLETED")
print("=" * 65)

for run, score in sorted(
    scores.items(),
    key=lambda item: -item[1],
):

    print(f"{run}: Macro-F1 = {score:.6f}")

print("\nSaved development scores:", summary_path)
print("Prediction directory:", OUTPUT_DIR)
print("\nAll three runs completed successfully.")
