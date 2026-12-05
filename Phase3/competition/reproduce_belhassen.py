
"""
SarcasmLens - Competition Reproduction

Participant: Belhassen Khefacha
Run 1: Multilingual BERT + MLP
Run 3: TF-IDF + Logistic Regression

Original training methodology preserved.
Local paths and reporting adapted.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer


# ============================================================
# 1. ARGUMENTS AND CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--run",
    choices=["run1", "run3", "all"],
    default="all",
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "competition" / "reproduced"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0

np.random.seed(SEED)

CLASSES = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

N_CLASSES = len(CLASSES)

CLASS_INDEX = {
    name: i
    for i, name in enumerate(CLASSES)
}

TEXT_COLS = [
    "parent_comment",
    "reply",
]

SPLITS = ["train", "dev", "test"]


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("=" * 65)
print("BELHASSEN KHEFACHA - COMPETITION REPRODUCTION")
print("=" * 65)

full = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={"id": str},
)

test = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype={"id": str},
)

sample = pd.read_csv(
    DATA_DIR / "sample_submission.csv",
    dtype={"id": str},
)

assert full["id"].is_unique
assert test["id"].is_unique
assert sample["id"].is_unique

assert set(test["id"]) == set(sample["id"])

assert set(full["id"]).isdisjoint(
    set(test["id"])
)

assert set(full["ground_truth"]) == set(CLASSES)


# ============================================================
# 3. ORIGINAL TRAIN / DEVELOPMENT SPLIT
# ============================================================

train, dev = train_test_split(
    full,
    test_size=0.2,
    stratify=full["ground_truth"],
    random_state=SEED,
)

train = train.reset_index(drop=True)
dev = dev.reset_index(drop=True)

y_train = (
    train["ground_truth"]
    .map(CLASS_INDEX)
    .to_numpy()
)

y_dev = (
    dev["ground_truth"]
    .map(CLASS_INDEX)
    .to_numpy()
)

for name, df in [
    ("Train", train),
    ("Development", dev),
    ("Test", test),
]:

    print(f"\n{name}: {len(df)} samples")

    if "ground_truth" in df.columns:

        print(
            df["ground_truth"].value_counts()
        )


# ============================================================
# 4. EVALUATION AND REPORTING HELPERS
# ============================================================

def macro_f1(true, pred):

    return f1_score(
        true,
        pred,
        average="macro",
        labels=range(N_CLASSES),
        zero_division=0,
    )


def save_submission(run_id, predictions):

    submission = pd.DataFrame({
        "id": test["id"],
        "ground_truth": [
            CLASSES[int(i)]
            for i in predictions
        ],
    })

    assert len(submission) == len(sample)
    assert list(submission.columns) == list(sample.columns)
    assert set(submission["id"]) == set(sample["id"])

    path = (
        OUTPUT_DIR
        / f"belhassen_{run_id}_submission.csv"
    )

    submission.to_csv(
        path,
        index=False,
    )

    print("\nTest prediction distribution:")

    print(
        submission["ground_truth"]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
    )

    print("\nSaved:", path)


def report_dev(predictions):

    score = macro_f1(
        y_dev,
        predictions,
    )

    accuracy = accuracy_score(
        y_dev,
        predictions,
    )

    print(f"\nDevelopment Macro-F1: {score:.6f}")
    print(f"Development accuracy: {accuracy:.6f}")

    print(
        classification_report(
            y_dev,
            predictions,
            labels=range(N_CLASSES),
            target_names=CLASSES,
            zero_division=0,
            digits=4,
        )
    )

    return score, accuracy


def save_dev_result(result):

    path = (
        OUTPUT_DIR
        / "belhassen_dev_scores.csv"
    )

    new_result = pd.DataFrame([result])

    if path.exists():

        previous = pd.read_csv(path)

        previous = previous[
            previous["run"] != result["run"]
        ]

        new_result = pd.concat(
            [previous, new_result],
            ignore_index=True,
        )

    new_result.to_csv(
        path,
        index=False,
    )

    print("Saved development scores:", path)


# ============================================================
# 5. RUN 1 - MULTILINGUAL BERT + MLP
# ============================================================

def reproduce_run1():

    import torch
    import torch.nn as nn

    from torch.utils.data import (
        TensorDataset,
        DataLoader,
    )

    from transformers import (
        AutoTokenizer,
        AutoModel,
    )

    print("\n" + "=" * 65)
    print("RUN 1 - MULTILINGUAL BERT + MLP")
    print("=" * 65)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.use_deterministic_algorithms(True)

    device = "cpu"

    MODEL_NAME = (
        "bert-base-multilingual-uncased"
    )

    print("Device:", device)
    print("BERT model:", MODEL_NAME)
    print("Loading tokenizer and pretrained BERT...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    bert = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(device).eval()

    # --------------------------------------------------------
    # Original BERT embedding extraction
    # --------------------------------------------------------

    def embed_texts(texts, batch_size=32):

        texts = texts.fillna("").tolist()

        out = []

        total_batches = (
            len(texts) + batch_size - 1
        ) // batch_size

        for batch_number, i in enumerate(
            range(0, len(texts), batch_size),
            start=1,
        ):

            print(
                f"  Embedding batch "
                f"{batch_number}/{total_batches}",
                flush=True,
            )

            inputs = tokenizer(
                texts[i:i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():

                embeddings = (
                    bert(**inputs)
                    .last_hidden_state[:, 0, :]
                    .cpu()
                )

                out.append(embeddings)

        return torch.cat(out)

    X_raw = {}

    for name, df in [
        ("train", train),
        ("dev", dev),
        ("test", test),
    ]:

        print(f"\nExtracting {name} parent embeddings...")

        parent_embeddings = embed_texts(
            df["parent_comment"]
        )

        print(f"\nExtracting {name} reply embeddings...")

        reply_embeddings = embed_texts(
            df["reply"]
        )

        X_raw[name] = torch.cat(
            [
                parent_embeddings,
                reply_embeddings,
            ],
            dim=1,
        )

        print(
            f"{name} feature shape:",
            tuple(X_raw[name].shape),
        )

    # --------------------------------------------------------
    # Original normalization
    # --------------------------------------------------------

    mean = X_raw["train"].mean(dim=0)

    std = (
        X_raw["train"].std(dim=0)
        + 1e-6
    )

    X = {
        split: (X_raw[split] - mean) / std
        for split in SPLITS
    }

    y = {
        "train": torch.tensor(
            y_train,
            dtype=torch.long,
        ),
        "dev": torch.tensor(
            y_dev,
            dtype=torch.long,
        ),
    }

    # --------------------------------------------------------
    # Original MLP classifier
    # --------------------------------------------------------

    class Classifier(nn.Module):

        def __init__(
            self,
            input_dim,
            hidden_dim,
        ):

            super().__init__()

            self.fc1 = nn.Linear(
                input_dim,
                hidden_dim,
            )

            self.relu = nn.ReLU()

            self.fc2 = nn.Linear(
                hidden_dim,
                len(CLASSES),
            )

        def forward(self, x):

            return self.fc2(
                self.relu(
                    self.fc1(x)
                )
            )

    loss_fn = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Original training loop
    # --------------------------------------------------------

    def train_model(
        train_X,
        train_y,
        dev_X,
        dev_y,
        hidden_dim,
        epochs,
    ):

        torch.manual_seed(SEED)

        model = Classifier(
            train_X.shape[1],
            hidden_dim,
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
        )

        loader = DataLoader(
            TensorDataset(
                train_X,
                train_y,
            ),
            batch_size=64,
            shuffle=True,
        )

        train_losses = []
        dev_losses = []

        for epoch in range(epochs):

            model.train()

            for xb, yb in loader:

                optimizer.zero_grad()

                loss = loss_fn(
                    model(xb),
                    yb,
                )

                loss.backward()

                optimizer.step()

            model.eval()

            with torch.no_grad():

                train_losses.append(
                    loss_fn(
                        model(train_X),
                        train_y,
                    ).item()
                )

                dev_losses.append(
                    loss_fn(
                        model(dev_X),
                        dev_y,
                    ).item()
                )

            print(
                f"Hidden {hidden_dim} | "
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Train loss: {train_losses[-1]:.4f} | "
                f"Dev loss: {dev_losses[-1]:.4f}",
                flush=True,
            )

        return model, train_losses, dev_losses

    def predict(model, features):

        model.eval()

        with torch.no_grad():

            return (
                model(features)
                .argmax(dim=1)
                .numpy()
            )

    # --------------------------------------------------------
    # Original hyperparameter selection
    # --------------------------------------------------------

    best_loss = None
    best_hidden = None
    best_epochs = None

    search_results = []

    for hidden_dim in [64, 256]:

        print(
            f"\nTraining hidden size {hidden_dim}..."
        )

        _, train_losses, dev_losses = train_model(
            X["train"],
            y["train"],
            X["dev"],
            y["dev"],
            hidden_dim,
            epochs=30,
        )

        lowest = min(dev_losses)

        best_epoch = (
            dev_losses.index(lowest) + 1
        )

        search_results.append({
            "hidden_dim": hidden_dim,
            "best_epoch": best_epoch,
            "lowest_dev_loss": lowest,
        })

        print(
            f"Hidden {hidden_dim} | "
            f"Lowest dev loss: {lowest:.6f} | "
            f"Best epoch: {best_epoch}"
        )

        if best_loss is None or lowest < best_loss:

            best_loss = lowest
            best_hidden = hidden_dim
            best_epochs = best_epoch

    print("\nChosen configuration:")

    print("Hidden dimension:", best_hidden)
    print("Epochs:", best_epochs)

    # --------------------------------------------------------
    # Retrain on original 512-sample training split
    # --------------------------------------------------------

    model, _, _ = train_model(
        X["train"],
        y["train"],
        X["dev"],
        y["dev"],
        best_hidden,
        best_epochs,
    )

    dev_pred = predict(
        model,
        X["dev"],
    )

    dev_f1, dev_accuracy = report_dev(
        dev_pred
    )

    test_pred = predict(
        model,
        X["test"],
    )

    save_submission(
        "run1",
        test_pred,
    )

    save_dev_result({
        "participant": "Belhassen Khefacha",
        "run": "run1",
        "approach": "Multilingual BERT CLS + MLP",
        "dev_macro_f1": dev_f1,
        "dev_accuracy": dev_accuracy,
        "hidden_dim": best_hidden,
        "epochs": best_epochs,
        "training_samples": len(train),
        "development_samples": len(dev),
    })

    pd.DataFrame(search_results).to_csv(
        OUTPUT_DIR / "belhassen_run1_search.csv",
        index=False,
    )

    print("\nRun 1 completed successfully.")


# ============================================================
# 6. RUN 3 - TF-IDF + LOGISTIC REGRESSION
# ============================================================

def reproduce_run3():

    print("\n" + "=" * 65)
    print("RUN 3 - TF-IDF + LOGISTIC REGRESSION")
    print("=" * 65)

    def tfidf_lr(analyzer, C):

        if analyzer == "word":

            kw = dict(
                analyzer="word",
                ngram_range=(1, 2),
            )

        else:

            kw = dict(
                analyzer="char_wb",
                ngram_range=(2, 5),
            )

        features = ColumnTransformer([
            (
                "parent_comment",
                TfidfVectorizer(
                    sublinear_tf=True,
                    min_df=2,
                    **kw,
                ),
                "parent_comment",
            ),
            (
                "reply",
                TfidfVectorizer(
                    sublinear_tf=True,
                    min_df=2,
                    **kw,
                ),
                "reply",
            ),
        ])

        return make_pipeline(
            features,
            LogisticRegression(
                C=C,
                class_weight="balanced",
                max_iter=5000,
            ),
        )

    # --------------------------------------------------------
    # Original hyperparameter search
    # --------------------------------------------------------

    best_run3 = None

    search_results = []

    for analyzer in ["word", "char_wb"]:

        for C in [0.1, 1, 10]:

            model3 = tfidf_lr(
                analyzer,
                C,
            ).fit(
                train[TEXT_COLS],
                y_train,
            )

            dev_pred = model3.predict(
                dev[TEXT_COLS]
            )

            f1 = macro_f1(
                y_dev,
                dev_pred,
            )

            print(
                f"Analyzer: {analyzer:7s} | "
                f"C: {C:4} | "
                f"Dev Macro-F1: {f1:.6f}"
            )

            result = {
                "analyzer": analyzer,
                "C": C,
                "dev_f1": f1,
            }

            search_results.append(result)

            if (
                best_run3 is None
                or f1 > best_run3["dev_f1"]
            ):

                best_run3 = result.copy()

    print("\nChosen configuration:")

    print(best_run3)

    # --------------------------------------------------------
    # Train on original 512-sample training split
    # --------------------------------------------------------

    run3_model = tfidf_lr(
        best_run3["analyzer"],
        best_run3["C"],
    ).fit(
        train[TEXT_COLS],
        y_train,
    )

    dev_pred = run3_model.predict(
        dev[TEXT_COLS]
    )

    dev_f1, dev_accuracy = report_dev(
        dev_pred
    )

    test_pred = run3_model.predict(
        test[TEXT_COLS]
    )

    save_submission(
        "run3",
        test_pred,
    )

    save_dev_result({
        "participant": "Belhassen Khefacha",
        "run": "run3",
        "approach": (
            f"TF-IDF {best_run3['analyzer']} "
            f"+ balanced LR"
        ),
        "dev_macro_f1": dev_f1,
        "dev_accuracy": dev_accuracy,
        "analyzer": best_run3["analyzer"],
        "C": best_run3["C"],
        "training_samples": len(train),
        "development_samples": len(dev),
    })

    pd.DataFrame(search_results).to_csv(
        OUTPUT_DIR / "belhassen_run3_search.csv",
        index=False,
    )

    print("\nRun 3 completed successfully.")


# ============================================================
# 7. EXECUTE SELECTED RUNS
# ============================================================

if __name__ == "__main__":

    if args.run in ["run1", "all"]:

        reproduce_run1()

    if args.run in ["run3", "all"]:

        reproduce_run3()

    print("\n" + "=" * 65)
    print("BELHASSEN REPRODUCTION COMPLETED")
    print("=" * 65)

    print("Executed:", args.run)

    print("Prediction directory:", OUTPUT_DIR)
