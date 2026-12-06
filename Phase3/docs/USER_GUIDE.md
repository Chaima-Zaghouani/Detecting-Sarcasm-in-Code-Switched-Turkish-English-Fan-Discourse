# SarcasmLens — User Guide

**ARI 510 | University of Michigan–Flint | Chaima Zaghouani**

## Overview

SarcasmLens is a research prototype that classifies Turkish–English replies as non-sarcastic, ambiguous or sarcastic using an optional parent comment. The selected model is SarcasmLens V2, a lightweight hybrid Logistic Regression classifier. No GPU, API key or paid inference service is needed.

## Option 1 — Use the public application

Open [SarcasmLens](https://sarcasmlens.streamlit.app/). No installation is required. If the application is asleep, use the wake-up control and wait for loading.

## Option 2 — Run locally

Requirements: Git, Python 3.12 and an authorized copy of the repository. From the repository root in Windows PowerShell:

```powershell
cd Phase3
py -3.12 -m venv .venv_deploy
.\.venv_deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_deploy\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

On Linux/macOS:

```bash
cd Phase3
python3.12 -m venv .venv_deploy
./.venv_deploy/bin/python -m pip install -r requirements.txt
./.venv_deploy/bin/python -m streamlit run app.py --server.port 8501
```

Once Streamlit has started successfully, open `http://localhost:8501` in your browser. Keep the terminal running while using the application. The localhost address refers to the computer running Streamlit and will not work when the local server is stopped.

If port 8501 is occupied, replace `--server.port 8501` with `--server.port 8502` and open `http://localhost:8502` instead.

Required files include `app.py`, `src/inference.py`, `src/sarcasm_features.py`, `src/app_utils.py`, `models/sarcasmlens_v2.joblib`, `models/sarcasmlens_v2_metadata.json`, `assets/style.css`, `.streamlit/config.toml` and `requirements.txt`. Use only trusted joblib artifacts; loading untrusted artifacts is unsafe. Package versions are pinned in `requirements.txt`. No model retraining is required when the required artifacts are available.

For immediate access without local installation, use the [public SarcasmLens application](https://sarcasmlens.streamlit.app/).

## Using the detector

1. Open Detector.
2. Enter the parent comment if available.
3. Enter a nonempty reply, or choose a built-in example.
4. Select **Analyze conversation**.
5. Review the predicted class, estimated probabilities, prediction time and linguistic indicators.

The parent comment provides context; the reply is the target of classification. Ambiguous means the intended meaning is uncertain, not necessarily that the model is uncertain. Estimated probabilities are uncalibrated and do not guarantee correctness. Linguistic indicators are heuristic cues, not causal explanations. Prediction time measures server-side inference, not total network or browser latency.

## Example conversations

| Button | Reference label | Observed prediction | Estimated confidence |
|---|---|---|---:|
| Non-sarcastic | non-sarcastic (illustrative) | non-sarcastic | 98.2% |
| Ambiguous | ambiguous (illustrative) | ambiguous | 55.6% |
| Sarcastic | sarcastic (selected historical test item) | sarcastic | 65.8% |
| Challenging example | sarcastic (illustrative) | non-sarcastic | 99.9% |

Examples were selected after inspecting predictions, not sampled independently. The historical example contains strong language and sensitive accident-related content and is outside fan discourse. Without its parent context, the model predicts ambiguous (64.9%). All 30 newly authored sarcastic examples in the 60-example demonstration set were missed, as were 200 additional authored sarcastic combinations. These are illustrative stress tests, not human-verified generalization estimates.

## Other sections

Dataset describes the original corpus and synthetic augmentation. Evaluation summarizes experimental performance. About explains the model and limitations. Model Comparison summarizes candidate trade-offs.

## Troubleshooting

- Empty reply: enter a nonempty reply; context alone is insufficient.
- Missing model: obtain the authorized V2 artifact and metadata; do not substitute V1 or V3.
- Import or version error: use the dedicated deployment environment and pinned requirements. In Windows PowerShell, run `.\.venv_deploy\Scripts\python.exe -m pip check` from Phase3. On Linux/macOS, run `./.venv_deploy/bin/python -m pip check`. Ensure the repository is up to date, stop the old Streamlit server with Ctrl+C in its terminal, and restart using the launch command above.
- Localhost connection refused: start Streamlit, wait for its local URL, and keep the terminal running. Use the URL printed by the active server.
- Port conflict: stop your previous Streamlit instance or use the alternate port above.
- Public application asleep: use the wake-up control and wait for loading.
- Unexpected prediction: review the context and limitations; do not treat a high probability as proof of intent.

## Responsible use

Do not submit identifying, confidential or sensitive text. The application is not designed for consequential moderation or judgments about individuals. Original test accuracy was 81.25% and macro-F1 was 52.27% after retrospective model selection. Only two sarcastic test examples were available; ambiguous recall was 11.54%. Independent generalization remains unverified.

Hosted benchmark (December 6, 2026): Chromium automation, three excluded warmups, five repetitions for each of four selected examples (20 timed requests). Server inference mean 13.87 ms, median 12.44 ms, p95 19.08 ms; browser click-to-metric-read mean 285.51 ms, median 253.01 ms, p95 362.42 ms. Browser timing includes automation, network and UI update, not full rendering or cold start. All 20 predictions matched the expected deployed outputs; this is a consistency check, not independent accuracy. See [hosted benchmark results](../results/hosted_benchmark/).

See [Model Card](MODEL_CARD.md), [Dataset Card](DATASET_CARD.md) and [AI Statement](AI_STATEMENT.md).
