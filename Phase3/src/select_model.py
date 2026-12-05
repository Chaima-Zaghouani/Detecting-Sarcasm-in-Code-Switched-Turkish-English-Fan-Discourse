
"""
SarcasmLens - Original deployment model selection.

Preserve the selected baseline before dataset augmentation.
"""

import json
import shutil
import hashlib
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "benchmark"

SELECTED_MODEL_ID = "jayden_run1"

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic",
]

# Load benchmark results.

benchmark = pd.read_csv(
    RESULTS_DIR / "candidate_benchmark.csv"
)

selected = benchmark.loc[
    benchmark["model_id"] == SELECTED_MODEL_ID
]

assert len(selected) == 1

selected = selected.iloc[0]

assert selected["reference_matches"] == 160

assert np.isclose(
    selected["full_macro_f1"],
    benchmark["full_macro_f1"].max()
)

# Preserve the original fitted model.

source = MODELS_DIR / "jayden_run1.joblib"

destination = (
    MODELS_DIR / "sarcasmlens_v1.joblib"
)

assert source.exists()

shutil.copy2(source, destination)

# Verify file integrity.

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


assert sha256(source) == sha256(destination)

# Verify the selected model.

model = joblib.load(destination)

assert set(model.classes_) == set(LABELS)

# Smoke test using an illustrative input.

sample = np.array([
    [
        "Harika, another perfect performance!",
        "",
        "",
        "",
    ]
], dtype=object)

prediction = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

assert prediction in LABELS

assert np.isclose(
    probabilities.sum(),
    1.0
)

# Save deployment metadata.

metadata = {
    "application": "SarcasmLens",
    "model_version": "v1",
    "model_id": SELECTED_MODEL_ID,
    "model_file": destination.name,

    "architecture":
        "Word and character TF-IDF "
        "+ class-weighted Logistic Regression",

    "model_credit":
        "Jayden Farrell - Competition Run 1",

    "selection_criterion":
        "Highest observed full-test Macro-F1 "
        "with low CPU inference latency "
        "and small serialized model size",

    "training_samples": 640,
    "test_samples": 160,

    "macro_f1": float(
        selected["full_macro_f1"]
    ),

    "accuracy": float(
        selected["accuracy"]
    ),

    "local_mean_latency_ms": float(
        selected["latency_mean_ms"]
    ),

    "local_p95_latency_ms": float(
        selected["latency_p95_ms"]
    ),

    "model_size_mib": float(
        selected["model_size_mib"]
    ),

    "feature_count": int(
        selected["feature_count"]
    ),

    "labels": LABELS,

    "input_fields": [
        "reply",
        "parent_comment",
        "platform",
        "language_mix",
    ],

    "used_input_fields": [
        "reply"
    ],

    "uses_context": False,

    "cpu_compatible": True,

    "paid_api_required": False,

    "data_augmentation_used": False,

    "sarcastic_class_f1": 0.0,

    "confidence_type":
        "Uncalibrated model probability",

    "deployed_latency_status":
        "Pending measurement",

    "model_status":
        "Selected original baseline",

    "model_sha256": sha256(destination),

    "limitations": [
        "Severe training class imbalance",
        "Only six sarcastic training samples",
        "Only two sarcastic test samples",
        "No correctly classified sarcastic test samples",
        "Parent comment is not used",
        "Selection based on observed competition test results",
        "Independent evaluation is required for future improvements",
        "Model probabilities are not calibrated",
    ],
}

with (
    MODELS_DIR / "sarcasmlens_v1_metadata.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Update benchmark summary.

summary_path = (
    RESULTS_DIR / "benchmark_summary.json"
)

with summary_path.open(
    encoding="utf-8"
) as file:

    summary = json.load(file)

summary["final_model_selection"] = (
    SELECTED_MODEL_ID
)

summary["deployment_model_version"] = "v1"

summary["deployment_model_file"] = (
    destination.name
)

summary["selection_status"] = (
    "Completed"
)

with summary_path.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
    )

# Final output.

print("=" * 70)
print("SARCASMLENS V1 MODEL SELECTION")
print("=" * 70)

print(json.dumps(
    metadata,
    indent=4,
    ensure_ascii=False,
))

print("\nSmoke test prediction:", prediction)

print("\nModel probabilities:")

for label, probability in zip(
    model.classes_,
    probabilities,
):

    print(
        f"{label}: {probability:.4f}"
    )

print("\n[PASS] Best original model selected")
print("[PASS] Original model preserved")
print("[PASS] File integrity verified")
print("[PASS] Model loading verified")
print("[PASS] Probability output verified")
print("[PASS] Deployment metadata saved")
print("[PASS] Benchmark summary updated")

print("\nDeployment model:")
print(destination)
