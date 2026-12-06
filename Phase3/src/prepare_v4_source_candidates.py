
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/augmentation/candidates/"
    "sarc_strict_fan_sarcastic.csv"
)

OUT = ROOT / "data/augmentation/v4/candidates"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = 300

df = pd.read_csv(
    SOURCE,
    dtype=str,
    keep_default_na=False
)

print("Original candidates:", len(df))

# Preserve source information.
required = [
    "id",
    "subreddit",
    "parent_comment",
    "reply",
    "source_label"
]

assert all(c in df.columns for c in required)

# Remove missing context and replies.
df = df[
    df["parent_comment"].str.strip().ne("")
    & df["reply"].str.strip().ne("")
].copy()

# Select manageable conversation lengths.
df["reply_words"] = df["reply"].str.split().str.len()
df["parent_words"] = (
    df["parent_comment"].str.split().str.len()
)

df = df[
    df["reply_words"].between(5, 80)
    & df["parent_words"].between(3, 150)
    & df["source_label"].eq("1")
].copy()

# Focus on fan communities.
fan_pattern = (
    r"soccer|football|basketball|nba|nfl|"
    r"movies|television|anime|manga|"
    r"gaming|leagueoflegends|roblox|"
    r"smite|pokemon|starwars|marvel|"
    r"music|kpop|gameofthrones|"
    r"overwatch|dota|cricket|tennis"
)

df = df[
    df["subreddit"].str.contains(
        fan_pattern,
        case=False,
        regex=True,
        na=False
    )
].copy()

def normalize(text):
    return re.sub(
        r"\s+", " ", str(text).casefold()
    ).strip()

df["_normalized_reply"] = (
    df["reply"].map(normalize)
)

df["_normalized_parent"] = (
    df["parent_comment"].map(normalize)
)

df = df.drop_duplicates(
    subset=["_normalized_reply"]
)

df = df.drop_duplicates(
    subset=["_normalized_parent"]
)

# Exclude exact overlaps with existing data.
reference_paths = [
    ROOT / "data/train.csv",
    ROOT / "data/test.csv",
    ROOT / "data/augmentation/processed/train_v3.csv",
    ROOT / "data/demonstration/candidate_examples.csv"
]

for path in reference_paths:

    ref = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    df = df[
        ~df["_normalized_reply"].isin(
            ref["reply"].map(normalize)
        )
        & ~df["_normalized_parent"].isin(
            ref["parent_comment"].map(normalize)
        )
    ].copy()

print("Eligible source candidates:", len(df))

# Limit dominance of individual communities.
df = df.sample(frac=1, random_state=SEED)

df = (
    df.groupby("subreddit", group_keys=False)
    .head(30)
)

n = min(TARGET, len(df))

selected = df.sample(
    n=n,
    random_state=SEED
).reset_index(drop=True)

queue = pd.DataFrame({
    "id": [
        f"v4_sarc_{i:04d}"
        for i in range(1, n + 1)
    ],
    "source_id": selected["id"],
    "source_dataset": "SARC",
    "source_subreddit": selected["subreddit"],
    "original_parent_comment": selected["parent_comment"],
    "original_reply": selected["reply"],
    "source_label": "sarcastic",
    "adapted_parent_comment": "",
    "adapted_reply": "",
    "proposed_label": "sarcastic",
    "verified_label": "",
    "provenance": "source_based_bilingual_adaptation",
    "same_sentence_verified": "",
    "fan_domain_verified": "",
    "sarcasm_preserved": "",
    "naturalness_verified": "",
    "human_verified": "False",
    "review_status": "pending",
    "review_notes": ""
})

path = OUT / "sarc_bilingual_adaptation_queue.csv"

queue.to_csv(
    path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSelected candidates:", len(queue))

print("\nCommunity distribution:")
print(
    queue["source_subreddit"]
    .value_counts()
    .to_string()
)

print("\nSaved:", path)
print("Human verification: pending")
print("SOURCE CANDIDATE PREPARATION COMPLETE")
