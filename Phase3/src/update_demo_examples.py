"""Prepare selected demonstration examples for SarcasmLens."""

from pathlib import Path
from pprint import pformat

import pandas as pd

from inference import load_model, predict

ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# Load the authorized historical example
# ============================================================

test = pd.read_csv(
    ROOT / "data/test.csv",
    dtype=str,
    keep_default_na=False
)

sample = test.loc[test["id"] == "rd_0191"]

if len(sample) != 1:
    raise ValueError("Historical example not found or duplicated.")

parent_sarc = sample.iloc[0]["parent_comment"]
reply_sarc = sample.iloc[0]["reply"]

# ============================================================
# Final dashboard examples
# ============================================================

examples = {
    "Non-sarcastic": (
        "Yeni bölüm nasıldı?",
        "Bence it was really good.",
        "non-sarcastic"
    ),

    "Ambiguous": (
        "The coach changed the formation again.",
        "Şaka gibi! Interesting decision. Maybe it is what we needed.",
        "ambiguous"
    ),

    "Sarcastic": (
        parent_sarc,
        reply_sarc,
        "sarcastic"
    ),

    "Challenging example": (
        "Takım yine kaybetti.",
        "Harika, another perfect performance!",
        "sarcastic"
    )
}

# ============================================================
# Validate using the actual deployed model
# ============================================================

model, metadata = load_model()

print("\nFINAL DEMONSTRATION VALIDATION\n")

for name, (parent, reply, expected) in examples.items():

    result = predict(model, parent, reply)

    print(
        f"{name:25s} | "
        f"{result['prediction']:15s} | "
        f"{result['confidence']:.2%}"
    )

    if name != "Challenging example":
        if result["prediction"] != expected:
            raise ValueError(
                f"Unexpected prediction for {name}. "
                "Application files have not been updated."
            )

# ============================================================
# Generate app_utils.py
# ============================================================

content = '''"""SarcasmLens presentation helpers."""

from sarcasm_features import cues

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

COLORS = [
    "#34d399",
    "#fbbf24",
    "#fb7185"
]

'''

content += "EXAMPLES = " + pformat(
    examples,
    width=100,
    sort_dicts=False
) + "\n\n"

content += '''
EXAMPLE_SOURCES = {
    "Non-sarcastic": "Selected illustrative example",
    "Ambiguous": "Selected illustrative example",
    "Sarcastic": "Selected historical test example (rd_0191)",
    "Challenging example": "Selected illustrative failure case"
}


def linguistic_indicators(parent, reply):

    c = cues(reply, parent)

    return {
        "Sentiment contrast": bool(c[7] or c[8]),
        "Mixed sentiment in reply": bool(c[9]),
        "Intensifier tokens": bool(c[11]),
        "Irony phrases": bool(c[12]),
        "Explicit /s marker": bool(c[13]),
        "Repeated punctuation": bool(c[17]),
        "Selected expressive emojis": bool(c[20]),
        "Bilingual dictionary cues": bool(c[24])
    }
'''

# ============================================================
# Save updated file
# ============================================================

path = ROOT / "src/app_utils.py"

compile(content, str(path), "exec")

path.write_text(content, encoding="utf-8")

print("\nUpdated:", path)
print("All three successful examples validated.")
print("The trained model remains unchanged.")