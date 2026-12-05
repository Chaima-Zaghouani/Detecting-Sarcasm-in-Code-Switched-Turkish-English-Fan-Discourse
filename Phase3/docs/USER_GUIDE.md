# SarcasmLens — User Guide

**ARI 510 | University of Michigan–Flint | Chaima Zaghouani**

## Overview

SarcasmLens is a research prototype that classifies Turkish–English replies as non-sarcastic, ambiguous or sarcastic using an optional parent comment. The selected model is SarcasmLens V2, a lightweight hybrid Logistic Regression classifier. No GPU, API key or paid inference service is needed.

## Run locally

Use Python 3.12 and an authorized copy of the repository. From its root in Windows PowerShell:

```powershell
cd Phase3
py -3.12 -m venv .venv_deploy
.\.venv_deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_deploy\Scripts\python.exe -m streamlit run app.py
```

On Linux/macOS, use `python3.12 -m venv .venv_deploy` and `.venv_deploy/bin/python` instead. Open http://localhost:8501 (or the address printed by Streamlit). If the port is occupied, append `--server.port 8502` to the launch command. Required files include `app.py`, `src/inference.py`, `src/sarcasm_features.py`, `src/app_utils.py`, `models/sarcasmlens_v2.joblib`, `models/sarcasmlens_v2_metadata.json`, `assets/style.css`, `.streamlit/config.toml` and `requirements.txt`. Use only trusted joblib artifacts. Public hosting URL: pending deployment.

## Using the detector

1. Open Detector.
2. Enter the parent comment if available.
3. Enter a nonempty reply, or choose a built-in example.
4. Select **Analyze conversation**.
5. Review the predicted class, estimated probabilities, prediction time and linguistic indicators.

The parent comment provides context; the reply is the target of classification. Ambiguous means the intended meaning is uncertain, not necessarily that the model is uncertain. Estimated probabilities are uncalibrated and do not guarantee correctness. Linguistic indicators are heuristic cues, not causal explanations. Prediction time measures server-side inference, not total network or browser latency.

## Example conversations

These authored examples illustrate intended meanings, not verified human labels.

| Parent comment | Reply | Intended class | Previously observed local prediction |
|---|---|---|---|
| Yeni bölüm nasıldı? | Bence it was really good. | non-sarcastic | non-sarcastic |
| Yeni transfer hakkında ne düşünüyorsun? | Interesting choice, bakalım. | ambiguous | non-sarcastic |
| Takım yine kaybetti. | Harika, another perfect performance! | sarcastic | non-sarcastic |
| Takım son sırada. | Tabii ki we are the best team ever /s | sarcastic | non-sarcastic |

The first example is a success; the others demonstrate meaningful limitations. All three classes have also been predicted correctly on selected original test examples in local testing. Those examples are not reproduced here because redistribution permission remains unverified.

## Other sections

Dataset describes the original corpus and synthetic augmentation. Evaluation summarizes experimental performance. About explains the model and limitations. The interface may be updated before public deployment.

## Troubleshooting

- Empty reply: enter a nonempty reply; context alone is insufficient.
- Missing model: obtain the authorized V2 artifact and metadata; do not substitute V1 or V3.
- Import or version error: use the dedicated deployment environment and pinned requirements; run `python -m pip check` with that environment's interpreter.
- Port conflict: use the alternate port above.
- Unexpected prediction: review the context and limitations; do not treat a high probability as proof of intent.

## Responsible use

Do not submit identifying, confidential or sensitive text. The application is not designed for consequential moderation or judgments about individuals. Original test accuracy was 81.25% and macro-F1 was 52.27% after retrospective model selection. Only two sarcastic test examples were available; ambiguous recall was 11.54%. Independent generalization and hosted latency remain unverified. See [Model Card](MODEL_CARD.md), [Dataset Card](DATASET_CARD.md) and [AI Statement](AI_STATEMENT.md).
