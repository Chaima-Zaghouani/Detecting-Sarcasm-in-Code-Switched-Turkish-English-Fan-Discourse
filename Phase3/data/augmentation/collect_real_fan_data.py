
"""
SarcasmLens V2 - Real Fan Discourse Collection

Local collection and annotation tool.
No paid API.
No automatic scraping.
No synthetic data generation.
"""

import hashlib
import html
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
AUG_DIR = DATA_DIR / "augmentation"

RAW_DIR = AUG_DIR / "raw"
CANDIDATE_DIR = AUG_DIR / "candidates"
VERIFIED_DIR = AUG_DIR / "verified"

for directory in [
    RAW_DIR,
    CANDIDATE_DIR,
    VERIFIED_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

OUTPUT = (
    CANDIDATE_DIR
    / "real_fan_collection.csv"
)

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

COMMUNITIES = [
    "galatasaray",
    "FenerbahceSK",
    "besiktas",
    "superlig",
    "trabzonspor",
    "Other"
]

COLUMNS = [
    "id",
    "platform",
    "subreddit",
    "thread_url",
    "parent_url",
    "source_url",
    "parent_comment",
    "reply",
    "timestamp",
    "language_mix",
    "source_dataset",
    "collection_timestamp",
    "preliminary_label",
    "same_sentence_verified",
    "fan_domain_verified",
    "parent_reply_verified",
    "source_verified",
    "human_written_verified",
    "data_use_permission",
    "permission_reference",
    "explicit_sarcasm_marker",
    "annotator_1",
    "annotator_2",
    "annotator_3",
    "verified_label",
    "review_status",
    "review_notes"
]

# ============================================================
# 2. Helpers
# ============================================================

def normalize(text):

    text = html.unescape(str(text))

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.casefold()

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def remove_sarcasm_marker(text):

    return re.sub(
        r"(?<!\w)/s(?!\w)",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()


def normalized_reply(text):

    return normalize(
        remove_sarcasm_marker(text)
    )


def valid_reddit_url(url):

    try:

        parsed = urlparse(url.strip())

        host = parsed.hostname or ""

        return (
            parsed.scheme == "https"
            and (
                host == "reddit.com"
                or host.endswith(".reddit.com")
            )
            and "/comments/" in parsed.path
        )

    except ValueError:

        return False


def make_id(parent, reply):

    text = (
        normalize(parent)
        + "|"
        + normalized_reply(reply)
    )

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:16]

    return f"real_fan_{digest}"


def load_collection():

    if OUTPUT.exists():

        return pd.read_csv(
            OUTPUT,
            dtype=str,
            keep_default_na=False
        )

    return pd.DataFrame(
        columns=COLUMNS
    )


def save_collection(df):

    temporary = OUTPUT.with_suffix(".tmp")

    df.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(OUTPUT)


def load_original_data():

    replies = set()
    test_parents = set()

    for filename in [
        "train.csv",
        "test.csv"
    ]:

        path = DATA_DIR / filename

        if not path.exists():

            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False
        )

        for row in df.to_dict("records"):

            replies.add(
                normalized_reply(row["reply"])
            )

            if filename == "test.csv":

                test_parents.add(
                    normalize(
                        row["parent_comment"]
                    )
                )

    return replies, test_parents


# ============================================================
# 3. Streamlit configuration
# ============================================================

st.set_page_config(
    page_title="SarcasmLens - Data Collection",
    page_icon="📚",
    layout="wide"
)

st.title(
    "SarcasmLens V2 — Real Data Collection"
)

st.caption(
    "Turkish–English Code-Switched Fan Discourse"
)

st.info(
    "Record only genuine, authorized source comments. "
    "Do not translate, rewrite, invent or artificially "
    "insert Turkish or English words."
)

collection = load_collection()

original_replies, original_test_parents = (
    load_original_data()
)

# ============================================================
# 4. Collection dashboard
# ============================================================

st.subheader("Collection progress")

counts = (
    collection["preliminary_label"]
    .value_counts()
    .to_dict()
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total candidates",
    len(collection)
)

c2.metric(
    "Sarcastic candidates",
    counts.get("sarcastic", 0)
)

c3.metric(
    "Ambiguous candidates",
    counts.get("ambiguous", 0)
)

c4.metric(
    "Verified samples",
    int(
        (
            collection["review_status"]
            == "verified"
        ).sum()
    )
)

st.caption(
    "Preliminary labels are not final ground truth."
)

# ============================================================
# 5. Data entry
# ============================================================

st.subheader("Add a real comment pair")

with st.form(
    "collection_form",
    clear_on_submit=False
):

    community = st.selectbox(
        "Subreddit",
        COMMUNITIES
    )

    other_community = st.text_input(
        "Other subreddit (if applicable)"
    )

    thread_url = st.text_input(
        "Original discussion thread URL"
    )

    parent_url = st.text_input(
        "Original parent comment URL"
    )

    source_url = st.text_input(
        "Original reply permalink"
    )

    timestamp = st.text_input(
        "Original publication timestamp",
        placeholder="YYYY-MM-DD HH:MM:SS UTC"
    )

    parent = st.text_area(
        "Original parent comment",
        height=150
    )

    reply = st.text_area(
        "Original reply",
        height=150
    )

    label = st.selectbox(
        "Preliminary sarcasm label",
        ["Select label"] + LABELS
    )

    st.markdown(
        "**Data quality verification**"
    )

    same_sentence = st.checkbox(
        "Turkish and English occur within "
        "the same sentence"
    )

    fan_domain = st.checkbox(
        "The conversation concerns fan discourse"
    )

    parent_reply = st.checkbox(
        "The parent and reply are directly related"
    )

    source_verified = st.checkbox(
        "I checked the original source and "
        "copied the text accurately"
    )

    human_written = st.checkbox(
        "The text appears naturally human-written "
        "with no known artificial modification"
    )

    permission = st.checkbox(
        "Collection and model-training use "
        "are authorized"
    )

    permission_reference = st.text_input(
        "Permission or data-use reference"
    )

    notes = st.text_area(
        "Review notes / ambiguity explanation",
        height=100
    )

    submitted = st.form_submit_button(
        "Save candidate",
        type="primary"
    )

# ============================================================
# 6. Validate and save
# ============================================================

if submitted:

    errors = []

    subreddit = (
        other_community.strip()
        if community == "Other"
        else community
    )

    if not subreddit:

        errors.append(
            "Subreddit is required."
        )

    if not parent.strip():

        errors.append(
            "Original parent comment is required."
        )

    if not reply.strip():

        errors.append(
            "Original reply is required."
        )

    if not valid_reddit_url(thread_url):

        errors.append(
            "Enter a valid Reddit discussion URL."
        )

    if not valid_reddit_url(parent_url):

        errors.append(
            "Enter a valid parent comment URL."
        )

    if not valid_reddit_url(source_url):

        errors.append(
            "Enter a valid reply permalink."
        )

    if source_url.strip() == parent_url.strip():

        errors.append(
            "Parent and reply URLs must differ."
        )

    if not timestamp.strip():

        errors.append(
            "Original timestamp is required."
        )

    else:

        try:

            pd.to_datetime(
                timestamp,
                utc=True,
                errors="raise"
            )

        except Exception:

            errors.append(
                "Invalid publication timestamp."
            )

    if label not in LABELS:

        errors.append(
            "Select a preliminary label."
        )

    if not same_sentence:

        errors.append(
            "Same-sentence code-switching "
            "must be verified."
        )

    if not fan_domain:

        errors.append(
            "Fan-domain relevance must be verified."
        )

    if not parent_reply:

        errors.append(
            "Parent–reply relationship must "
            "be verified."
        )

    if not source_verified:

        errors.append(
            "Original source must be verified."
        )

    if not human_written:

        errors.append(
            "Human-written status must be assessed."
        )

    if not permission:

        errors.append(
            "Data-use authorization is required."
        )

    if not permission_reference.strip():

        errors.append(
            "Provide a permission reference."
        )

    reply_norm = normalized_reply(reply)

    parent_norm = normalize(parent)

    sample_id = make_id(
        parent,
        reply
    )

    if reply_norm in original_replies:

        errors.append(
            "Reply already exists in the "
            "original dataset."
        )

    if parent_norm in original_test_parents:

        errors.append(
            "Parent overlaps the original "
            "test dataset."
        )

    existing_replies = {
        normalized_reply(text)
        for text in collection["reply"]
    }

    if reply_norm in existing_replies:

        errors.append(
            "Duplicate collected reply."
        )

    if sample_id in set(collection["id"]):

        errors.append(
            "Duplicate sample ID."
        )

    if source_url.strip() in set(
        collection["source_url"]
    ):

        errors.append(
            "This source URL already exists."
        )

    if errors:

        for error in errors:

            st.error(error)

    else:

        record = {

            "id": sample_id,

            "platform": "Reddit",

            "subreddit": subreddit,

            "thread_url": thread_url.strip(),

            "parent_url": parent_url.strip(),

            "source_url": source_url.strip(),

            "parent_comment": parent,

            "reply": reply,

            "timestamp": timestamp.strip(),

            "language_mix": "Mixed",

            "source_dataset":
                "Targeted real fan collection",

            "collection_timestamp":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "preliminary_label": label,

            "same_sentence_verified": "yes",

            "fan_domain_verified": "yes",

            "parent_reply_verified": "yes",

            "source_verified": "yes",

            "human_written_verified": "yes",

            "data_use_permission": "yes",

            "permission_reference":
                permission_reference.strip(),

            "explicit_sarcasm_marker":
                str(
                    bool(
                        re.search(
                            r"(?<!\w)/s(?!\w)",
                            reply,
                            flags=re.IGNORECASE
                        )
                    )
                ),

            "annotator_1": "",

            "annotator_2": "",

            "annotator_3": "",

            "verified_label": "",

            "review_status":
                "pending_independent_annotation",

            "review_notes": notes
        }

        updated = pd.concat(
            [
                collection,
                pd.DataFrame([record])
            ],
            ignore_index=True
        )

        save_collection(updated)

        st.success(
            f"Candidate saved: {sample_id}"
        )

        st.caption(
            "Refresh the page to update the dashboard."
        )

# ============================================================
# 7. Review collected candidates
# ============================================================

st.divider()

st.subheader("Collected candidates")

collection = load_collection()

if collection.empty:

    st.warning(
        "No real candidates collected yet."
    )

else:

    display_columns = [
        "id",
        "subreddit",
        "parent_comment",
        "reply",
        "preliminary_label",
        "review_status"
    ]

    st.dataframe(
        collection[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Preliminary label distribution"
    )

    distribution = (
        collection["preliminary_label"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    st.bar_chart(distribution)

    st.download_button(
        "Export private candidate CSV",
        data=collection.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="real_fan_collection.csv",
        mime="text/csv"
    )

st.caption(
    "Private research data. Do not publish source "
    "comments without appropriate permission."
)
