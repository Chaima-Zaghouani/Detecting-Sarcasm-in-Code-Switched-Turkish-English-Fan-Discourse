
"""
SARC Turkish-English candidate refinement.

Purpose:
    Extract genuine potential Turkish-English code-switched
    fan discourse from previously screened SARC candidates.

Important:
    - No synthetic data generation.
    - No modification of original comments.
    - No automatic acceptance into training.
    - No modification of original train/test files.
    - Human verification is required.
"""

import re
import html
import json
import unicodedata
from pathlib import Path

import pandas as pd

# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"

CANDIDATE_DIR = (
    DATA_DIR / "augmentation" / "candidates"
)

RESULTS_DIR = ROOT / "results" / "augmentation"

SOURCE = CANDIDATE_DIR / "sarc_fan_candidates.csv"

CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Strong Turkish vocabulary
# ============================================================

TURKISH_STRONG = set("""
çünkü cunku
değil degil
şimdi simdi
bence
böyle boyle
şöyle soyle
gerçekten gercekten
hayır hayir
aynen
kardeşim kardesim
abicim
arkadaş arkadas
arkadaşlar arkadaslar
oğlum oglum
vallahi
inşallah insallah
maşallah masallah
mükemmel mukemmel
teşekkür tesekkur
tebrikler
yazık yazik
olmuş olmus
keşke keske
bilmiyorum
biliyorum
sanırım sanirim
istiyorum
istemiyorum
bizim
sizin
onların onlarin
takım takim
takımı takimi
takımımız takimimiz
oyuncu
oyuncular
hakem
hakemler
kaleci
şampiyon sampiyon
şampiyonluk sampiyonluk
kazanmak
kaybetmek
kazandık kazandik
kaybettik
bölüm bolum
bölümler bolumler
saçma sacma
rezalet
lütfen lutfen
herkes
kimse
hiçbir hicbir
biraz
sadece
aslında aslinda
neyse
bakalım bakalim
öyle oyle
güzel guzel
çok
için
önce
maç
maçı maci
maçlar maclar
şaka
nasıl
müthiş
harika
yapıyor yapiyor
yapmış yapmis
yaptı yapti
geldi
gitti
değildi degildi
olacak
olmaz
olsun
oluyor
kazandı kazandi
kaybetti
atmış atmis
anlamadım anlamadim
anladım anladim
inanılmaz inanilmaz
inanamıyorum inanamiyorum
muhteşem muhtesem
berbat
komedi
saçmalık sacmalik
yeter
yeterli
haklısın haklisin
katılıyorum katiliyorum
katılmıyorum katilmiyorum
düşünüyorum dusunuyorum
seviyorum
sevmiyorum
beğendim begendim
beğenmedim begenmedim
""".split())

# ============================================================
# 3. Weak Turkish indicators
# ============================================================

# These words are insufficient by themselves because
# some can also occur in English, names or other languages.

TURKISH_WEAK = set("""
ama
yani
neden
evet
tamam
abi
hocam
lan
valla
tabii
tabi
yok
var
yine
hala
hâlâ
hadi
daha
sonra
futbol
gol
dizi
komik
cok
icin
once
mac
saka
nasil
bu
bir
ben
sen
biz
siz
ile
ve
ya
""".split())

# ============================================================
# 4. English vocabulary
# ============================================================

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
another performance
playing played
everyone everything
nothing something
people today tomorrow
absolutely completely
wonderful incredible
actually obviously
literally definitely
""".split())

# ============================================================
# 5. Regular expressions
# ============================================================

# CRITICAL FIX:
# Never use re.IGNORECASE for Turkish-specific characters.
#
# Unicode case-insensitive matching can treat English "i"
# as equivalent to Turkish dotless "ı".

TURKISH_DISTINCTIVE = re.compile(
    r"[ğışĞİŞ]"
)

TURKISH_ACCENTED = re.compile(
    r"[çğıöşüÇĞİÖŞÜ]"
)

TOKEN_PATTERN = re.compile(
    r"[^\W\d_]+",
    flags=re.UNICODE
)

SENTENCE_PATTERN = re.compile(
    r"[.!?;\n]+"
)

URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    flags=re.IGNORECASE
)

SARCASM_MARKER = re.compile(
    r"(?<!\w)/s(?!\w)",
    flags=re.IGNORECASE
)

# ============================================================
# 6. Turkish fan communities
# ============================================================

TURKISH_FAN_SUBREDDITS = set("""
galatasaray
fenerbahce
fenerbahcesk
besiktas
trabzonspor
superlig
turkishdramas
turkishtvserials
""".split())

TURKISH_FAN_TERMS = set("""
galatasaray
fenerbahce
fenerbahçe
besiktas
beşiktaş
trabzonspor
süperlig
superlig
hakem
kaleci
şampiyon
sampiyon
futbol
maç
takım
takim
oyuncu
dizi
bölüm
bolum
""".split())

# ============================================================
# 7. Text helpers
# ============================================================

def normalize(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    # Preserve Turkish casing correctly.

    text = text.translate(
        str.maketrans({
            "I": "I",
            "İ": "i"
        })
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def tokenize(text):

    return TOKEN_PATTERN.findall(
        normalize(text)
    )


def remove_urls_and_quotes(text):

    text = html.unescape(str(text))

    text = URL_PATTERN.sub(
        " ",
        text
    )

    # Remove Reddit blockquotes only for screening.
    # Original reply remains unchanged in the CSV.

    lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(">")
    ]

    return "\n".join(lines)


# ============================================================
# 8. Corrected language screening
# ============================================================

def strict_language_screen(reply):

    if pd.isna(reply):
        return None

    text = remove_urls_and_quotes(reply)

    sentences = SENTENCE_PATTERN.split(text)

    matches = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        tokens = set(tokenize(sentence))

        if len(tokens) < 3:
            continue

        strong = tokens & TURKISH_STRONG

        weak = tokens & TURKISH_WEAK

        english = tokens & ENGLISH_WORDS

        distinctive = {
            token
            for token in tokens
            if TURKISH_DISTINCTIVE.search(token)
        }

        accented = {
            token
            for token in strong
            if TURKISH_ACCENTED.search(token)
        }

        # Require at least two distinct English words.

        english_ok = len(english) >= 2

        if not english_ok:
            continue

        # ----------------------------------------------------
        # High-confidence candidate:
        #
        # At least two strong Turkish words, OR
        # one strong Turkish word with additional Turkish
        # evidence.
        # ----------------------------------------------------

        high_confidence = (
            len(strong) >= 2
            or (
                len(strong) >= 1
                and len(accented) >= 1
            )
            or (
                len(strong) >= 1
                and len(weak) >= 2
            )
        )

        # ----------------------------------------------------
        # Medium-confidence candidate:
        #
        # One strong Turkish word and sufficient English
        # evidence. Useful for short code-switched replies.
        # ----------------------------------------------------

        medium_confidence = (
            len(strong) >= 1
            and len(english) >= 2
        )

        if high_confidence:

            confidence_level = "high"

        elif medium_confidence:

            confidence_level = "medium"

        else:

            continue

        # Ranking score only.
        # This is NOT a calibrated language probability.

        score = (
            5 * len(strong)
            + 3 * len(accented)
            + 2 * len(distinctive & strong)
            + min(len(weak), 3)
            + min(len(english), 5)
        )

        matches.append({
            "sentence": sentence,
            "strong_turkish": sorted(strong),
            "weak_turkish": sorted(weak),
            "distinctive_turkish": sorted(distinctive),
            "accented_turkish": sorted(accented),
            "english": sorted(english),
            "confidence_level": confidence_level,
            "score": score
        })

    if not matches:
        return None

    # Prefer high-confidence evidence first.

    return max(
        matches,
        key=lambda item: (
            item["confidence_level"] == "high",
            item["score"]
        )
    )


# ============================================================
# 9. Automatic sanity checks
# ============================================================

def run_sanity_checks():

    test_cases = [

        # English-only negative examples

        (
            "I think this team is playing very well.",
            False
        ),

        (
            "Winning the game was really amazing.",
            False
        ),

        (
            "This is the best player in the league.",
            False
        ),

        (
            "Once we beat Barca we will win the league.",
            False
        ),

        (
            "The coach was doing an AMA.",
            False
        ),

        (
            "VAR is the best thing in football.",
            False
        ),

        (
            "I am using a Mac and it works perfectly.",
            False
        ),

        (
            "The player is having an incredible season.",
            False
        ),

        # Turkish-English positive examples

        (
            "Bence bu takım is the best in the league.",
            True
        ),

        (
            "Çok güzel, another amazing performance.",
            True
        ),

        (
            "Gerçekten mükemmel, what a great team.",
            True
        ),

        (
            "Harika, another perfect performance.",
            True
        ),

        (
            "Aynen, this is the best coach ever.",
            True
        ),

        (
            "Tebrikler, what an amazing player.",
            True
        ),

        # Turkish-only negative example

        (
            "Bu takım gerçekten çok güzel oynuyor.",
            False
        ),

        # Switching between separate sentences

        (
            "Bu takım çok güzel. This is amazing.",
            False
        ),

        # English text with a Turkish blockquote

        (
            "> Bu takım gerçekten çok güzel.\n"
            "This is the best team.",
            False
        )
    ]

    print("\n" + "=" * 70)
    print("LANGUAGE SCREENING SANITY CHECKS")
    print("=" * 70)

    passed = 0

    for sentence, expected in test_cases:

        evidence = strict_language_screen(
            sentence
        )

        actual = evidence is not None

        success = actual == expected

        status = "PASS" if success else "FAIL"

        print(
            f"{status} | "
            f"Expected: {expected} | "
            f"Actual: {actual} | "
            f"{sentence}"
        )

        if not success:

            raise AssertionError(
                f"Language screening failed: {sentence}"
            )

        passed += 1

    # Direct regression tests for the Unicode bug.

    assert TURKISH_DISTINCTIVE.search(
        "winning"
    ) is None

    assert TURKISH_DISTINCTIVE.search(
        "interesting"
    ) is None

    assert TURKISH_DISTINCTIVE.search(
        "playing"
    ) is None

    assert TURKISH_DISTINCTIVE.search(
        "şimdi"
    ) is not None

    assert TURKISH_DISTINCTIVE.search(
        "takım"
    ) is not None

    print(
        f"\nAll {passed}/{len(test_cases)} "
        "language screening checks passed."
    )

    print("Unicode regression checks passed.")

    return passed


# ============================================================
# 10. Load original dataset
# ============================================================

def load_original_data():

    original_ids = set()
    original_replies = set()
    original_pairs = set()
    original_test_parents = set()

    for filename in ["train.csv", "test.csv"]:

        path = DATA_DIR / filename

        if not path.exists():

            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype={"id": str}
        )

        required = {
            "id",
            "parent_comment",
            "reply"
        }

        missing = required - set(df.columns)

        if missing:

            raise ValueError(
                f"{filename}: Missing columns {missing}"
            )

        for row in df.to_dict("records"):

            original_ids.add(str(row["id"]))

            reply = normalize(row["reply"])

            parent = normalize(
                row["parent_comment"]
            )

            if reply:

                original_replies.add(reply)

            original_pairs.add(
                (parent, reply)
            )

            if filename == "test.csv" and parent:

                original_test_parents.add(parent)

    return (
        original_ids,
        original_replies,
        original_pairs,
        original_test_parents
    )


# ============================================================
# 11. Fan-domain evidence
# ============================================================

def fan_domain_evidence(
    subreddit,
    parent,
    reply
):

    community = normalize(subreddit)

    turkish_community = (
        community in TURKISH_FAN_SUBREDDITS
    )

    tokens = set(
        tokenize(f"{parent} {reply}")
    )

    terms = sorted(
        tokens & TURKISH_FAN_TERMS
    )

    return turkish_community, terms


# ============================================================
# 12. Main extraction
# ============================================================

def main():

    print("=" * 70)
    print("CORRECTED TURKISH-ENGLISH REFINEMENT")
    print("=" * 70)

    print("Project root:", ROOT)
    print("Source file:", SOURCE)

    # Run tests before processing any data.

    passed_tests = run_sanity_checks()

    if not SOURCE.exists():

        raise FileNotFoundError(SOURCE)

    (
        original_ids,
        original_replies,
        original_pairs,
        original_test_parents
    ) = load_original_data()

    print("\nORIGINAL DATASET")

    print(
        "Original unique IDs:",
        len(original_ids)
    )

    print(
        "Original unique replies:",
        len(original_replies)
    )

    print(
        "Original unique pairs:",
        len(original_pairs)
    )

    print(
        "Original test parents:",
        len(original_test_parents)
    )

    # --------------------------------------------------------
    # Load previously extracted fan candidates
    # --------------------------------------------------------

    df = pd.read_csv(
        SOURCE,
        dtype={"id": str},
        low_memory=False
    )

    required = {
        "id",
        "reply",
        "parent_comment",
        "source_label",
        "subreddit"
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    print("\nInitial candidates:", len(df))

    records = []

    seen_ids = set()
    seen_replies = set()

    stats = {
        "initial_fan_candidates": len(df),
        "sanity_checks_passed": passed_tests,
        "invalid_source_labels": 0,
        "missing_context_or_reply": 0,
        "rejected_language_screen": 0,
        "original_dataset_overlap": 0,
        "original_test_parent_overlap": 0,
        "duplicate_candidates": 0,
        "high_confidence_candidates": 0,
        "medium_confidence_candidates": 0
    }

    # --------------------------------------------------------
    # Process candidates
    # --------------------------------------------------------

    for i, row in enumerate(
        df.to_dict("records"),
        start=1
    ):

        if i % 5000 == 0:

            print(
                f"Processed: {i:,} | "
                f"Retained: {len(records):,}",
                flush=True
            )

        if row["source_label"] not in (0, 1):

            stats["invalid_source_labels"] += 1

            continue

        if (
            pd.isna(row["reply"])
            or pd.isna(row["parent_comment"])
        ):

            stats["missing_context_or_reply"] += 1

            continue

        reply = str(row["reply"])

        parent = str(row["parent_comment"])

        if not reply.strip() or not parent.strip():

            stats["missing_context_or_reply"] += 1

            continue

        # ----------------------------------------------------
        # Language screening
        # ----------------------------------------------------

        evidence = strict_language_screen(reply)

        if evidence is None:

            stats["rejected_language_screen"] += 1

            continue

        # ----------------------------------------------------
        # Duplicate and leakage screening
        # ----------------------------------------------------

        sample_id = str(row["id"])

        reply_norm = normalize(reply)

        parent_norm = normalize(parent)

        if (
            sample_id in original_ids
            or reply_norm in original_replies
            or (parent_norm, reply_norm) in original_pairs
        ):

            stats["original_dataset_overlap"] += 1

            continue

        if parent_norm in original_test_parents:

            stats["original_test_parent_overlap"] += 1

            continue

        if (
            sample_id in seen_ids
            or reply_norm in seen_replies
        ):

            stats["duplicate_candidates"] += 1

            continue

        seen_ids.add(sample_id)

        seen_replies.add(reply_norm)

        # ----------------------------------------------------
        # Fan-domain screening
        # ----------------------------------------------------

        turkish_community, fan_terms = (
            fan_domain_evidence(
                row["subreddit"],
                parent,
                reply
            )
        )

        marker = bool(
            SARCASM_MARKER.search(reply)
        )

        confidence_level = (
            evidence["confidence_level"]
        )

        if confidence_level == "high":

            stats["high_confidence_candidates"] += 1

        else:

            stats["medium_confidence_candidates"] += 1

        # ----------------------------------------------------
        # Candidate ranking
        # ----------------------------------------------------

        priority_score = (
            evidence["score"]
            + 10 * int(turkish_community)
            + 5 * int(bool(fan_terms))
            + 3 * int(row["source_label"] == 1)
            + 2 * int(marker)
        )

        # Preserve original reply and parent text.

        row.update({

            "strict_matched_sentence":
                evidence["sentence"],

            "strict_turkish_words":
                ", ".join(
                    evidence["strong_turkish"]
                ),

            "strict_weak_turkish_words":
                ", ".join(
                    evidence["weak_turkish"]
                ),

            "strict_distinctive_words":
                ", ".join(
                    evidence["distinctive_turkish"]
                ),

            "strict_accented_words":
                ", ".join(
                    evidence["accented_turkish"]
                ),

            "strict_english_words":
                ", ".join(
                    evidence["english"]
                ),

            "strict_language_score":
                evidence["score"],

            "language_candidate_level":
                confidence_level,

            "turkish_fan_subreddit":
                turkish_community,

            "turkish_fan_terms":
                ", ".join(fan_terms),

            "explicit_sarcasm_marker":
                marker,

            "refined_priority_score":
                priority_score,

            "verified_label": "",

            "same_sentence_verified": "",

            "fan_domain_verified": "",

            "parent_reply_verified": "",

            "source_verified": "",

            "review_status": "pending",

            "review_notes": ""
        })

        records.append(row)

    # ========================================================
    # 13. Prepare output DataFrames
    # ========================================================

    extra_columns = [
        "strict_matched_sentence",
        "strict_turkish_words",
        "strict_weak_turkish_words",
        "strict_distinctive_words",
        "strict_accented_words",
        "strict_english_words",
        "strict_language_score",
        "language_candidate_level",
        "turkish_fan_subreddit",
        "turkish_fan_terms",
        "explicit_sarcasm_marker",
        "refined_priority_score",
        "verified_label",
        "same_sentence_verified",
        "fan_domain_verified",
        "parent_reply_verified",
        "source_verified",
        "review_status",
        "review_notes"
    ]

    output_columns = list(
        dict.fromkeys(
            list(df.columns) + extra_columns
        )
    )

    refined = pd.DataFrame(
        records,
        columns=output_columns
    )

    if not refined.empty:

        refined["_language_rank"] = (
            refined["language_candidate_level"]
            .map({
                "high": 2,
                "medium": 1
            })
        )

        refined = refined.sort_values(
            [
                "_language_rank",
                "source_label",
                "refined_priority_score"
            ],
            ascending=[
                False,
                False,
                False
            ]
        ).reset_index(drop=True)

        refined = refined.drop(
            columns=["_language_rank"]
        )

    assert refined["id"].is_unique

    # ========================================================
    # 14. Separate candidate categories
    # ========================================================

    sarcastic = refined[
        refined["source_label"] == 1
    ].copy()

    non_sarcastic = refined[
        refined["source_label"] == 0
    ].copy()

    high = refined[
        refined["language_candidate_level"] == "high"
    ].copy()

    medium = refined[
        refined["language_candidate_level"] == "medium"
    ].copy()

    high_sarcastic = high[
        high["source_label"] == 1
    ].copy()

    medium_sarcastic = medium[
        medium["source_label"] == 1
    ].copy()

    high_non_sarcastic = high[
        high["source_label"] == 0
    ].copy()

    turkish_fan_candidates = refined[
        refined["turkish_fan_subreddit"] == True
    ].copy()

    # ========================================================
    # 15. Save corrected results
    # ========================================================

    # New filenames preserve previous extraction results.

    outputs = {

        "sarc_corrected_fan_candidates.csv":
            refined,

        "sarc_corrected_fan_sarcastic.csv":
            sarcastic,

        "sarc_corrected_fan_non_sarcastic.csv":
            non_sarcastic,

        "sarc_high_confidence_candidates.csv":
            high,

        "sarc_medium_confidence_candidates.csv":
            medium,

        "sarc_high_confidence_sarcastic.csv":
            high_sarcastic,

        "sarc_medium_confidence_sarcastic.csv":
            medium_sarcastic,

        "sarc_high_confidence_non_sarcastic.csv":
            high_non_sarcastic,

        "sarc_turkish_fan_communities.csv":
            turkish_fan_candidates
    }

    print("\n" + "=" * 70)
    print("SAVING CORRECTED CANDIDATES")
    print("=" * 70)

    for filename, data in outputs.items():

        path = CANDIDATE_DIR / filename

        data.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"Saved: {filename} "
            f"({len(data):,} rows)"
        )

    # ========================================================
    # 16. Prepare manual verification queue
    # ========================================================

    review_columns = [
        "id",
        "platform",
        "subreddit",
        "parent_comment",
        "reply",
        "timestamp",
        "language_mix",
        "source_dataset",
        "source_label",
        "source_label_name",
        "strict_matched_sentence",
        "strict_turkish_words",
        "strict_english_words",
        "language_candidate_level",
        "turkish_fan_subreddit",
        "turkish_fan_terms",
        "explicit_sarcasm_marker",
        "refined_priority_score",
        "verified_label",
        "same_sentence_verified",
        "fan_domain_verified",
        "parent_reply_verified",
        "source_verified",
        "review_status",
        "review_notes"
    ]

    review_columns = [
        column
        for column in review_columns
        if column in refined.columns
    ]

    review_queue = refined[
        review_columns
    ].copy()

    review_path = (
        CANDIDATE_DIR
        / "sarc_manual_verification_queue.csv"
    )

    # Never overwrite completed human annotations.

    if not review_path.exists():

        review_queue.to_csv(
            review_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"Saved: {review_path.name} "
            f"({len(review_queue):,} rows)"
        )

    else:

        print(
            "Existing manual verification queue "
            "preserved."
        )

    # ========================================================
    # 17. Summary
    # ========================================================

    stats.update({

        "corrected_candidates":
            len(refined),

        "removed_candidates":
            len(df) - len(refined),

        "corrected_sarcastic_candidates":
            len(sarcastic),

        "corrected_non_sarcastic_candidates":
            len(non_sarcastic),

        "high_confidence_sarcastic":
            len(high_sarcastic),

        "medium_confidence_sarcastic":
            len(medium_sarcastic),

        "high_confidence_non_sarcastic":
            len(high_non_sarcastic),

        "turkish_fan_community_candidates":
            len(turkish_fan_candidates),

        "retention_percentage":
            round(
                100 * len(refined) / len(df),
                4
            ) if len(df) else 0.0,

        "automatically_verified_samples": 0,

        "synthetic_samples": 0,

        "original_dataset_modified": False,

        "language_screening_method":
            "Conservative Turkish-English lexical heuristic",

        "unicode_matching_corrected": True,

        "human_verification_required": True
    })

    summary_path = (
        RESULTS_DIR
        / "sarc_corrected_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stats,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ========================================================
    # 18. Subreddit distribution
    # ========================================================

    subreddit_distribution = (
        refined.groupby(
            [
                "subreddit",
                "source_label",
                "language_candidate_level"
            ]
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )

    subreddit_distribution.to_csv(
        RESULTS_DIR
        / "sarc_corrected_subreddits.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 19. Final console output
    # ========================================================

    print("\n" + "=" * 70)
    print("CORRECTED SCREENING SUMMARY")
    print("=" * 70)

    for key, value in stats.items():

        print(f"{key}: {value}")

    display_columns = [
        "id",
        "subreddit",
        "strict_matched_sentence",
        "strict_turkish_words",
        "language_candidate_level",
        "refined_priority_score"
    ]

    print("\n" + "=" * 70)
    print("TOP HIGH-CONFIDENCE SARCASM CANDIDATES")
    print("=" * 70)

    if high_sarcastic.empty:

        print("No high-confidence candidates found.")

    else:

        print(
            high_sarcastic[
                display_columns
            ].head(30).to_string(index=False)
        )

    print("\n" + "=" * 70)
    print("TOP MEDIUM-CONFIDENCE SARCASM CANDIDATES")
    print("=" * 70)

    if medium_sarcastic.empty:

        print("No medium-confidence candidates found.")

    else:

        print(
            medium_sarcastic[
                display_columns
            ].head(20).to_string(index=False)
        )

    print("\n" + "=" * 70)
    print("TOP CANDIDATE SUBREDDITS")
    print("=" * 70)

    print(
        refined["subreddit"]
        .value_counts()
        .head(20)
    )

    print("\nExtraction completed successfully.")

    print("Original comments were preserved.")

    print("No synthetic samples were generated.")

    print("Original train/test files are unchanged.")

    print("All new candidates require human verification.")


# ============================================================
# 20. Entry point
# ============================================================

if __name__ == "__main__":

    main()
