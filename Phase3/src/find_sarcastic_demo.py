import itertools
import pandas as pd
from pathlib import Path
from inference import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final_demonstration"
OUT.mkdir(parents=True, exist_ok=True)

model, metadata = load_model()

parents = [
    "The team lost every match this season.",
    "Takım yine son dakikada kaybetti.",
    "The goalkeeper conceded five goals.",
    "Hakem yine yanlış karar verdi.",
    "The coach made another terrible decision.",
    "Takım bütün sezon boyunca hiç kazanamadı.",
    "Our striker missed an open goal.",
    "Savunma yine beş gol yedi.",
    "The player missed three penalties.",
    "The coach blamed everyone except himself."
]

replies = [
    "Wow, cidden, what an amazing performance.",
    "Must be amazing to be the best team ever, değil mi?",
    "Wow. Cidden, must be amazing to never make a mistake.",
    "Tabii canım, what a brilliant decision.",
    "Oh wow, gerçekten world-class football.",
    "Cidden, what a genius. Absolutely incredible.",
    "Wow, harika! We are clearly the best team in the world.",
    "Tabii ki, because everything is going perfectly.",
    "Must be nice to be so perfect, gerçekten.",
    "Wow. Cidden, must be amazing to always be right.",
    "Harika, another masterclass in how not to play football.",
    "Oh sure, mükemmel, nothing could possibly go wrong.",
    "Bravo gerçekten, what a spectacular disaster.",
    "Wow, cidden, give this guy an award for being a genius.",
    "Must be amazing to have such a brilliant coach, değil mi?",
    "Tabii canım, clearly the greatest performance ever.",
    "Wow. Cidden, I am so impressed by this incredible talent.",
    "Gerçekten amazing. Who needs to win matches anyway?",
    "Oh yes, because losing every game is definitely success.",
    "Cidden, must be amazing to think you can never be wrong."
]

rows = []

for i, (parent, reply) in enumerate(
    itertools.product(parents, replies), start=1
):
    result = predict(model, parent, reply)

    rows.append({
        "id": f"demo_sarc_{i:03d}",
        "parent_comment": parent,
        "reply": reply,
        "intended_label": "sarcastic",
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "sarcastic_probability":
            result["probabilities"]["sarcastic"],
        "ambiguous_probability":
            result["probabilities"]["ambiguous"],
        "non_sarcastic_probability":
            result["probabilities"]["non-sarcastic"],
        "matches": result["prediction"] == "sarcastic"
    })

df = pd.DataFrame(rows)

df = df.sort_values(
    "sarcastic_probability",
    ascending=False
)

correct = df[df["matches"]].copy()

df.to_csv(
    OUT / "sarcastic_demo_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

correct.to_csv(
    OUT / "successful_sarcastic_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("SARCASTIC DEMONSTRATION SEARCH")
print("=" * 70)

print(f"Total examples: {len(df)}")
print(f"Sarcastic predictions: {len(correct)}")

print("\nPrediction distribution:")
print(df["prediction"].value_counts())

print("\nTOP 10 CANDIDATES:")

for row in df.head(10).itertuples(index=False):
    print("-" * 70)
    print(f"ID: {row.id}")
    print(f"Parent: {row.parent_comment}")
    print(f"Reply: {row.reply}")
    print(f"Prediction: {row.prediction}")
    print(f"Confidence: {row.confidence:.2%}")
    print(
        f"Sarcastic probability: "
        f"{row.sarcastic_probability:.2%}"
    )

print("\nResults saved to:", OUT)

if correct.empty:
    print("\nNo successful sarcastic example found.")
else:
    print("\nSuccessful sarcastic candidates found.")
    print("Review their intended meaning before deployment.")