
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "augmentation" / "raw"
CANDIDATE_DIR = DATA_DIR / "augmentation" / "candidates"
RESULTS_DIR = ROOT / "results" / "augmentation"

SOURCE = RAW_DIR / "train-balanced-sarcasm.csv"

CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50000

# ============================================================
# Turkish and English language screening
# ============================================================

TURKISH_WORDS = set("""
ama yani çünkü cunku için icin değil degil
bence zaten şimdi simdi sonra önce once
böyle boyle şöyle soyle çok cok daha
neden nasıl nasil gerçekten gercekten
evet hayır hayir tamam aynen tabii tabi
abi abicim kardeşim kardesim arkadaş arkadas
hocam oğlum oglum lan vallahi valla
inşallah insallah maşallah masallah
harika mükemmel mukemmel güzel guzel
teşekkür tesekkur tebrikler yazık yazik
yok var olsun olmuş olmus
keşke keske yine hala hâlâ
bilmiyorum biliyorum sanırım sanirim
istiyorum istemiyorum
bizim sizin onların onlarin
takım takim oyuncu maç mac
hakem kaleci futbol şampiyon sampiyon
gol atmak kazanmak kaybetmek
dizi bölüm bolum oyuncular
şaka saka komik saçma sacma
rezalet yeter lütfen lutfen
gerizekalı gerizekali
herkes kimse hiçbir hicbir
biraz sadece aslında aslinda
neyse hadi bakalım bakalim
aynen öyle oyle
""".split())

ENGLISH_WORDS = set("""
the this that these those
is are was were be been being
have has had do does did
will would should could can cannot
you your yours they their them
we our ours he she his her
it its my me myself
not never always again really
very much many more most
what when where why how
who which because although
with without from into about
and but or if then than
good great amazing perfect
best worst terrible awful
team player coach referee
game match season episode
show series character actor
win lose lost winning losing
love hate like think know
want need hope sure right
wrong funny joke thanks
""".split())

TURKISH_CHARS = re.compile(r"[çğıöşü]", re.IGNORECASE)

TOKEN_PATTERN = re.compile(
    r"[^\W\d_]+",
    flags=re.UNICODE
)

SENTENCE_PATTERN = re.compile(
    r"[.!?;\n]+"
)

SARCASM_MARKER = re.compile(
    r"(?<!\w)/s(?!\w)",
    flags=re.IGNORECASE
)

# ============================================================
# Fan-related communities
# ============================================================

FAN_SUBREDDITS = set("""
soccer football superlig
galatasaray fenerbahce fenerbahcesk
besiktas trabzonspor
realmadrid barca liverpoolfc
reddevils gunners chelseafc
coys mcfc juventus
nba basketball formula1
television movies anime
turkishdramas turkishtvserials
kpop music gaming
leagueoflegends
""".split())

FAN_TERMS = set("""
galatasaray fenerbahce fenerbahçe
besiktas beşiktaş trabzonspor
superlig süperlig
football soccer goalkeeper
referee striker midfielder
penalty championship
champions league
futbol hakem kaleci
maç takım şampiyon
episode season finale
character fandom
concert album singer
dizi bölüm
""".split())

# ============================================================
# Helpers
# ============================================================

def normalize(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return TOKEN_PATTERN.findall(normalize(text))


def stable_id(comment, parent, subreddit):
    value = "|".join([
        normalize(comment),
        normalize(parent),
        normalize(subreddit)
    ])

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:16]

    return f"sarc_{digest}"


def language_evidence(text):
    tokens = tokenize(text)

    tr_words = sorted(
        set(tokens) & TURKISH_WORDS
    )

    en_words = sorted(
        set(tokens) & ENGLISH_WORDS
    )

    tr_chars = bool(
        TURKISH_CHARS.search(text)
    )

    return tr_words, en_words, tr_chars


def same_sentence_candidate(text):
    sentences = SENTENCE_PATTERN.split(
        html.unescape(str(text))
    )

    matches = []

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        tr, en, tr_chars = language_evidence(sentence)

        turkish_signal = bool(tr) or tr_chars
        english_signal = len(en) >= 2

        if turkish_signal and english_signal:
            matches.append({
                "sentence": sentence,
                "turkish_words": tr,
                "english_words": en,
                "turkish_characters": tr_chars
            })

    return matches


def fan_domain_candidate(subreddit, parent, reply):
    subreddit = normalize(subreddit)

    community_match = subreddit in FAN_SUBREDDITS

    combined_tokens = set(
        tokenize(f"{parent} {reply}")
    )

    term_matches = sorted(
        combined_tokens & FAN_TERMS
    )

    return community_match, term_matches


# ============================================================
# Load original dataset for leakage checks
# ============================================================

print("=" * 70)
print("SARC REAL DATA CANDIDATE EXTRACTION")
print("=" * 70)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

original_replies = set()
original_pairs = set()
original_test_parents = set()

for filename in ["train.csv", "test.csv"]:

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, dtype={"id": str})

    for _, row in df.iterrows():

        reply = normalize(row["reply"])
        parent = normalize(row["parent_comment"])

        original_replies.add(reply)
        original_pairs.add((parent, reply))

        if filename == "test.csv" and parent:
            original_test_parents.add(parent)

print("Original unique replies:", len(original_replies))
print("Original unique pairs:", len(original_pairs))
print("Original test parents:", len(original_test_parents))

# ============================================================
# Candidate extraction
# ============================================================

required_columns = [
    "label",
    "comment",
    "subreddit",
    "created_utc",
    "parent_comment"
]

header = pd.read_csv(SOURCE, nrows=0)

missing = set(required_columns) - set(header.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

records = []
seen_replies = set()

stats = {
    "total_rows": 0,
    "source_sarcastic": 0,
    "source_non_sarcastic": 0,
    "invalid_labels": 0,
    "missing_context_or_reply": 0,
    "language_candidates": 0,
    "original_dataset_overlap": 0,
    "original_test_parent_overlap": 0,
    "duplicate_candidates": 0,
    "retained_candidates": 0
}

reader = pd.read_csv(
    SOURCE,
    usecols=required_columns,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

for chunk_number, chunk in enumerate(reader, start=1):

    stats["total_rows"] += len(chunk)

    for row in chunk.itertuples(index=False):

        if row.label not in (0, 1):
            stats["invalid_labels"] += 1
            continue

        label = int(row.label)

        if label == 1:
            stats["source_sarcastic"] += 1
        else:
            stats["source_non_sarcastic"] += 1

        if pd.isna(row.comment) or pd.isna(row.parent_comment):
            stats["missing_context_or_reply"] += 1
            continue

        reply = str(row.comment).strip()
        parent = str(row.parent_comment).strip()

        subreddit = (
            "" if pd.isna(row.subreddit)
            else str(row.subreddit)
        )

        if not reply or not parent:
            stats["missing_context_or_reply"] += 1
            continue

        # Screen the original reply.
        # Never insert Turkish or English words.

        evidence = same_sentence_candidate(reply)

        if not evidence:
            continue

        stats["language_candidates"] += 1

        reply_norm = normalize(reply)
        parent_norm = normalize(parent)

        # Exclude exact normalized overlap with original data.

        if (
            reply_norm in original_replies
            or (parent_norm, reply_norm) in original_pairs
        ):
            stats["original_dataset_overlap"] += 1
            continue

        # Avoid sharing original test parent comments.

        if parent_norm in original_test_parents:
            stats["original_test_parent_overlap"] += 1
            continue

        if reply_norm in seen_replies:
            stats["duplicate_candidates"] += 1
            continue

        seen_replies.add(reply_norm)

        community_match, fan_terms = fan_domain_candidate(
            subreddit,
            parent,
            reply
        )

        tr_words = sorted({
            word
            for item in evidence
            for word in item["turkish_words"]
        })

        en_words = sorted({
            word
            for item in evidence
            for word in item["english_words"]
        })

        has_tr_chars = any(
            item["turkish_characters"]
            for item in evidence
        )

        marker = bool(
            SARCASM_MARKER.search(reply)
        )

        # Heuristic ranking only, not a probability.

        priority_score = (
            10 * int(community_match)
            + 5 * int(bool(fan_terms))
            + 4 * int(label == 1)
            + 3 * int(marker)
            + 2 * int(has_tr_chars)
            + min(len(tr_words), 5)
            + min(len(en_words), 5)
        )

        records.append({
            "id": stable_id(reply, parent, subreddit),
            "platform": "Reddit",
            "subreddit": subreddit,
            "parent_comment": parent,
            "reply": reply,
            "timestamp": row.created_utc,
            "language_mix": "Mixed",
            "source_dataset": "SARC",
            "source_file": SOURCE.name,
            "source_label": label,
            "source_label_name": (
                "sarcastic" if label == 1
                else "non-sarcastic"
            ),
            "turkish_evidence": ", ".join(tr_words),
            "english_evidence": ", ".join(en_words),
            "turkish_characters": has_tr_chars,
            "matched_sentences": json.dumps(
                [item["sentence"] for item in evidence],
                ensure_ascii=False
            ),
            "explicit_sarcasm_marker": marker,
            "fan_subreddit_candidate": community_match,
            "fan_term_matches": ", ".join(fan_terms),
            "fan_domain_candidate": (
                community_match or bool(fan_terms)
            ),
            "priority_score": priority_score,
            "verified_label": "",
            "same_sentence_verified": "",
            "fan_domain_verified": "",
            "parent_reply_verified": "",
            "source_verified": "",
            "review_status": "pending",
            "review_notes": ""
        })

    print(
        f"Chunk {chunk_number:03d} | "
        f"Processed: {stats['total_rows']:,} | "
        f"Candidates: {len(records):,}",
        flush=True
    )

# ============================================================
# Save candidates
# ============================================================

if not records:
    print("\nNo candidates found.")

    with open(
        RESULTS_DIR / "sarc_extraction_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(stats, f, indent=4)

    raise SystemExit(0)

candidates = pd.DataFrame(records)

candidates = candidates.sort_values(
    ["fan_domain_candidate", "source_label", "priority_score"],
    ascending=[False, False, False]
).reset_index(drop=True)

assert candidates["id"].is_unique

sarcastic = candidates[
    candidates["source_label"] == 1
].copy()

non_sarcastic = candidates[
    candidates["source_label"] == 0
].copy()

fan_candidates = candidates[
    candidates["fan_domain_candidate"]
].copy()

fan_sarcastic = fan_candidates[
    fan_candidates["source_label"] == 1
].copy()

fan_non_sarcastic = fan_candidates[
    fan_candidates["source_label"] == 0
].copy()

outputs = {
    "sarc_all_candidates.csv": candidates,
    "sarc_sarcastic_candidates.csv": sarcastic,
    "sarc_non_sarcastic_candidates.csv": non_sarcastic,
    "sarc_fan_candidates.csv": fan_candidates,
    "sarc_fan_sarcastic_candidates.csv": fan_sarcastic,
    "sarc_fan_non_sarcastic_candidates.csv": fan_non_sarcastic
}

for filename, df in outputs.items():

    path = CANDIDATE_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {filename} ({len(df):,} rows)")

# ============================================================
# Summary
# ============================================================

stats.update({
    "retained_candidates": len(candidates),
    "sarcastic_candidates": len(sarcastic),
    "non_sarcastic_candidates": len(non_sarcastic),
    "fan_candidates": len(fan_candidates),
    "fan_sarcastic_candidates": len(fan_sarcastic),
    "fan_non_sarcastic_candidates": len(fan_non_sarcastic),
    "verified_samples": 0,
    "synthetic_samples": 0,
    "original_dataset_modified": False
})

with open(
    RESULTS_DIR / "sarc_extraction_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(stats, f, indent=4)

subreddit_distribution = (
    candidates.groupby(["subreddit", "source_label"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

subreddit_distribution.to_csv(
    RESULTS_DIR / "sarc_candidate_subreddits.csv",
    index=False
)

print("\n" + "=" * 70)
print("EXTRACTION SUMMARY")
print("=" * 70)

for key, value in stats.items():
    print(f"{key}: {value}")

print("\nTOP CANDIDATE SUBREDDITS")
print(candidates["subreddit"].value_counts().head(20))

print("\nTOP FAN SARCASM CANDIDATES")

print(
    fan_sarcastic[
        ["id", "subreddit", "reply", "priority_score"]
    ].head(20).to_string(index=False)
)

print("\nExtraction completed successfully.")
print("All candidates require manual verification.")
print("Original training and testing files are unchanged.")
