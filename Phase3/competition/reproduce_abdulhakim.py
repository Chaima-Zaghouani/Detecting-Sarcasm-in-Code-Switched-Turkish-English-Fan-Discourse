
"""
SarcasmLens - Competition Reproduction

Participant: Abdulhakim Abayu
Run: 1
Model: TFIDF-REPLY-SHIFT

Original learning methodology preserved.
Local dataset and output paths adapted.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "competition" / "reproduced"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

WEIGHTS = {
    "non-sarcastic": 1.0,
    "ambiguous": 2.0,
    "sarcastic": 3.0,
}


# ============================================================
# 2. ORIGINAL TEXT PREPROCESSING
# ============================================================

def clean(t):

    t = (
        str(t)
        .lower()
        .replace("&gt;", " quotetok ")
        .replace("&amp;", "&")
    )

    t = re.sub(
        r"https?://\S+",
        " urltok ",
        t,
    )

    return re.sub(
        r"\s+",
        " ",
        t,
    ).strip()


# ============================================================
# 3. ORIGINAL MODEL TRAINING
# ============================================================

def fit(texts, y):

    vec = TfidfVectorizer(
        preprocessor=clean,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    clf = LogisticRegression(
        C=10,
        class_weight="balanced",
        max_iter=5000,
    )

    clf.fit(
        vec.fit_transform(texts),
        y,
    )

    return vec, clf


# ============================================================
# 4. ORIGINAL PROBABILITY ADJUSTMENT
# ============================================================

def predict(vec, clf, texts):

    w = np.array([
        WEIGHTS[c]
        for c in clf.classes_
    ])

    probabilities = clf.predict_proba(
        vec.transform(texts)
    )

    adjusted_probabilities = probabilities * w

    return clf.classes_[
        np.argmax(
            adjusted_probabilities,
            axis=1,
        )
    ]


# ============================================================
# 5. LOAD DATASETS
# ============================================================

print("=" * 65)
print("ABDULHAKIM ABAYU - COMPETITION REPRODUCTION")
print("=" * 65)

train = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={"id": str},
)

test = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype={"id": str},
)

X = train["reply"].fillna("").values

y = train["ground_truth"].values

X_test = test["reply"].fillna("").values

assert len(train) == 640
assert len(test) == 160

assert set(y) == set(LABELS)

assert train["id"].is_unique
assert test["id"].is_unique

assert set(train["id"]).isdisjoint(
    set(test["id"])
)

print("Training samples:", len(train))
print("Testing samples:", len(test))

print("\nTraining class distribution:")
print(train["ground_truth"].value_counts())


# ============================================================
# 6. ORIGINAL REPEATED CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("REPEATED STRATIFIED CROSS-VALIDATION")
print("=" * 65)

scores = []

preds = np.empty(
    len(y),
    dtype=object,
)

rskf = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=SEED,
)

for i, (tr, te) in enumerate(
    rskf.split(X, y)
):

    repeat_number = i // 5 + 1
    fold_number = i % 5 + 1

    print(
        f"Repeat {repeat_number}/5 "
        f"- Fold {fold_number}/5"
    )

    vec, clf = fit(
        X[tr],
        y[tr],
    )

    preds[te] = predict(
        vec,
        clf,
        X[te],
    )

    if (i + 1) % 5 == 0:

        score = f1_score(
            y,
            preds,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        scores.append(score)

        print(
            f"Repeat {repeat_number} "
            f"Macro-F1: {score:.6f}"
        )


mean_score = float(np.mean(scores))
std_score = float(np.std(scores))

print("\nDevelopment results:")

print(
    f"CV Macro-F1: "
    f"{mean_score:.6f} +/- {std_score:.6f}"
)


# ============================================================
# 7. TRAIN FINAL MODEL
# ============================================================

print("\n" + "=" * 65)
print("FINAL MODEL TRAINING")
print("=" * 65)

print("Training on all 640 training samples...")

vec, clf = fit(X, y)

predictions = predict(
    vec,
    clf,
    X_test,
)

assert len(predictions) == len(test)

assert set(predictions) <= set(LABELS)


# ============================================================
# 8. SAVE TEST PREDICTIONS
# ============================================================

submission = pd.DataFrame({
    "id": test["id"],
    "ground_truth": predictions,
})

submission_path = (
    OUTPUT_DIR
    / "abdulhakim_run1_submission.csv"
)

submission.to_csv(
    submission_path,
    index=False,
)

print("\nTest prediction distribution:")

print(
    submission["ground_truth"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)

print("\nSaved:", submission_path)


# ============================================================
# 9. SAVE DEVELOPMENT SCORES
# ============================================================

summary = pd.DataFrame([{
    "participant": "Abdulhakim Abayu",
    "run": "run1",
    "dev_macro_f1": mean_score,
    "dev_macro_f1_std": std_score,
    "cv_folds": 5,
    "cv_repeats": 5,
}])

summary_path = (
    OUTPUT_DIR
    / "abdulhakim_dev_scores.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)

repeat_results = pd.DataFrame({
    "repeat": range(1, 6),
    "macro_f1": scores,
})

repeat_results.to_csv(
    OUTPUT_DIR / "abdulhakim_cv_repeats.csv",
    index=False,
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ABDULHAKIM REPRODUCTION COMPLETED")
print("=" * 65)

print(
    f"Development Macro-F1: {mean_score:.6f}"
)

print(
    f"Standard deviation: {std_score:.6f}"
)

print("Test predictions:", len(submission))

print("Development scores:", summary_path)

print("Prediction directory:", OUTPUT_DIR)

print("\nRun 1 completed successfully.")
