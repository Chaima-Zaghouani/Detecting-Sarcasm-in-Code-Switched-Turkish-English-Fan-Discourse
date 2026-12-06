# Model Card — SarcasmLens V2

## 1. Model overview

- **Project:** Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse
- **Developer:** Chaima Zaghouani
- **Version:** SarcasmLens V2
- **Candidate:** `hybrid_lr_v1_weight1`
- **Artifact:** `models/sarcasmlens_v2.joblib`
- **Task:** Three-class text classification
- **Labels:** non-sarcastic, ambiguous, sarcastic
- **Deployment:** CPU-based Streamlit application; no paid API required.

## 2. Architecture

The model combines reply and parent-comment word/character TF-IDF representations with 26 handcrafted linguistic features. These features capture selected sentiment contrasts, irony markers, exaggeration, punctuation, emojis and bilingual lexical cues. Feature block weights are 1.0 for reply, 0.5 for parent context and 0.25 for linguistic features. A class-weighted logistic regression classifier produces class probabilities. These probabilities have not been calibrated and must not be interpreted as verified probabilities of correctness. Linguistic indicators are descriptive cues, not causal explanations.

## 3. Training data and procedure

The final model uses only the original 640 training examples: 528 non-sarcastic, 106 ambiguous and 6 sarcastic. Additional Phase 3 augmentation was investigated but is not used in this artifact; the original corpus includes earlier synthetically adapted replies. The original 160-example test set contains 132 non-sarcastic, 26 ambiguous and 2 sarcastic examples. See [Dataset Card](DATASET_CARD.md).

Development used three-fold stratified grouped cross-validation with normalized parent comments as grouping keys. The final classifier was fitted on all 640 original training examples. Exact implementation and hyperparameters are recorded in `src/train_final_models.py`, `src/sarcasm_features.py` and the model metadata. The original test set was examined during iterative development and final selection; consequently, the reported test results are retrospective rather than an independent estimate of generalization.

## 4. Evaluation

Macro-F1 is the primary metric because of severe class imbalance. Accuracy and per-class F1 and recall provide complementary information. All three labels are included in macro-F1.

| Class | Support | Correct | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Non-sarcastic | 132 | 126 | 95.45 | 89.68 |
| Ambiguous | 26 | 3 | 11.54 | 17.14 |
| Sarcastic | 2 | 1 | 50.00 | 50.00 |

Overall accuracy: **81.25% (130/160)**. Macro-F1: **52.27%**. Weighted F1: **77.40%**. Public split macro-F1: 37.19%; private split macro-F1: 56.14%. Each split contains 80 examples. The small minority-class support makes these scores unstable.

## 5. Candidate comparison and selection

| Candidate | Mean grouped CV Macro-F1 (%) | Full test Macro-F1 (%) | Test accuracy (%) |
|---|---:|---:|---:|
| Reply-only TF-IDF + LR (competition winner reproduction) | — | 44.48 | 86.25 |
| Hybrid SVM | 45.42 | 35.21 | 83.75 |
| Hybrid LR (V2) | 45.36 | 52.27 | 81.25 |
| Fine-tuned mBERT fusion LR (V3, fixed five epochs) | 47.02 | 49.21 | 77.50 |

V3 achieved the highest grouped CV macro-F1 among these candidates. V2 achieved the highest observed full-test macro-F1 and offers a substantially lower deployment cost. V2 is therefore selected retrospectively for deployment, not claimed to be universally superior. The reproduced competition winner has higher accuracy, but zero sarcastic F1. V2 improves observed macro-F1 by 7.80 percentage points relative to that reproduction.

## 6. Computational efficiency

Controlled local CPU benchmark: single thread, 100 original training inputs, 10 warmups and 300 timed predictions per model; separate processes. V3 used FP32 CPU inference.

| Metric | V2 | V3 |
|---|---:|---:|
| Mean inference latency (ms) | 3.64 | 149.13 |
| P95 inference latency (ms) | 5.23 | 190.92 |
| Artifact size (MiB) | 2.34 | 683.64 |
| Peak process RSS (MiB) | 194.12 | 1480.80 |
| Model loading time (s) | 1.00 | 7.67 |

V2 is approximately 41 times faster and 292 times smaller in this benchmark. These measurements are local, not hosted end-to-end latency. Hosted benchmark (December 6, 2026): Chromium automation, three excluded warmups, five repetitions for each of four selected examples (20 timed requests). Server inference mean 13.87 ms, median 12.44 ms, p95 19.08 ms; browser click-to-metric-read mean 285.51 ms, median 253.01 ms, p95 362.42 ms. Browser timing includes automation, network and UI update, not full rendering or cold start. All 20 predictions matched the expected deployed outputs; this is a consistency check, not independent accuracy. See `results/hosted_benchmark/` (relative to Phase3). External user testing remains pending.

## 7. Intended use

Educational and research demonstration of sarcasm classification in Turkish–English code-switched conversations. The Streamlit interface accepts a required reply and optional parent comment, reports a predicted class, estimated class probabilities and server-side prediction latency, and displays selected linguistic indicators. The application is not intended for automated moderation, disciplinary decisions, profiling or other consequential judgments about people.

## 8. Limitations and risks

- Only six sarcastic training examples and two sarcastic test examples; reliable sarcasm detection has not been established.
- Ambiguous recall is only 11.54%; the model often predicts the majority class.
- Five-annotator agreement is low (Fleiss' kappa approximately 0.128), reflecting subjective interpretation and labeling uncertainty.
- Context, cultural knowledge, slang, irony and evolving language can cause errors, including high-confidence errors.
- Dataset coverage is dominated by Reddit; fandom-specific and broader cross-platform generalization are not established.
- Shared parent comments across the original train/test split and retrospective test reuse limit independence.
- No probability calibration, independent external evaluation or demographic fairness evaluation has been established.
- AI-assisted qualitative error analysis requires human verification.

## 9. Reproducibility and deployment verification

Relevant scripts: `src/train_final_models.py`, `src/prepare_deployment_model.py`, `src/inference.py`, `src/sarcasm_features.py`, `src/audit_deployment_model.py`, `src/benchmark_final_fusion.py`, `src/evaluate_final_fusion.py`, `src/finalize_model_selection.py`.

Evidence: `results/final_models/`, `results/deployment_audit/`, `results/final_fusion_benchmark/`, `results/final_fusion_evaluation/`, `results/final_selection/`.

The local deployment audit reproduced all 160 reference predictions and passed six input-validation checks. Local examples demonstrated all three output classes, but newly authored examples also exposed failures. Public deployment was verified on December 6, 2026.

| Button | Reference label | Observed prediction | Estimated confidence |
|---|---|---|---:|
| Non-sarcastic | non-sarcastic (illustrative) | non-sarcastic | 98.2% |
| Ambiguous | ambiguous (illustrative) | ambiguous | 55.6% |
| Sarcastic | sarcastic (selected historical test item) | sarcastic | 65.8% |
| Challenging example | sarcastic (illustrative) | non-sarcastic | 99.9% |

Examples were selected after inspecting predictions, not sampled independently. The historical example contains strong language and sensitive accident-related content and is outside fan discourse. Without its parent context, the model predicts ambiguous (64.9%). All 30 newly authored sarcastic examples in the 60-example demonstration set were missed, as were 200 additional authored sarcastic combinations. These are illustrative stress tests, not human-verified generalization estimates. Use the pinned deployment dependencies in `requirements.txt`; GPU research dependencies are not needed for V2.

## 10. Credits, licensing and privacy

Credit Jayden Farrell for the reproduced competition reply-only baseline and the other competition participants for their evaluated approaches. The final hybrid model extends the lexical baseline with contextual and linguistic features. See the [dataset license](../../Dataset/LICENSE.md) and [credits documentation](CREDITS.md). Original project software is offered under the [MIT License](../../LICENSE) within its stated scope. The [model licensing notice](../models/LICENSE.md) grants no additional model redistribution license. The original [training split](../data/train.csv), [test inputs](../data/test.csv) and [solution labels](../data/solution.csv) are publicly tracked. Original Reddit and YouTube text is not automatically relicensed by the project. Confirm redistribution permissions for data and trained artifacts before public release. Do not enter personal or sensitive information into the public application.

## 11. Status

Selected research prototype; local inference and [public hosting](https://sarcasmlens.streamlit.app) verified. Hosted latency measured. External user testing, final permission review and human verification of AI-assisted analysis remain pending.

## Additional exploratory experiments

| Candidate / protocol | Mean grouped CV Macro-F1 |
|---|---:|
| V4 hybrid LR (weight 5) | 34.63% |
| V5 hybrid LR (weight 1) | 38.86% |
| V5 XLM-R fusion SVM | 45.58% |
| Nested CV adjusted mBERT fusion | 50.36% |
| Nested CV tuned ensemble | 49.50% |
| Qwen context six-shot | 28.19% |
| Qwen context three-shot | 27.86% |
| Qwen reply zero-shot | 15.98% |
| Qwen context zero-shot | 11.24% |

The ensemble protocol uses three outer folds and two inner folds. It is retrospective because the original dataset and folds were previously examined. Qwen2.5-7B-Instruct was evaluated locally on the 640 original training examples using grouped-fold demonstrations where applicable, not on the historical test set. The requested revision was `a09a35458c702b33eeacc393d103063234e8bc28`; resolved revision was not recorded. Exploratory reuse of OOF predictions yielded 50.80% mean fold macro-F1 for context-zero LLM fusion versus 50.46% for adjusted hybrid scores alone; this is not independent nested evaluation. The small improvement and large inference cost did not justify deployment.

| Final candidate | Historical test Macro-F1 | Accuracy |
|---|---:|---:|
| V2 original | 52.27% | 81.25% |
| V2 adjusted | 51.38% | 73.75% |
| V3 original | 49.21% | 77.50% |
| V3 adjusted | 33.54% | 70.63% |

The original V2 remains selected. See `results/augmentation_v4/`, `results/augmentation_v5/`, `results/ensemble/`, `results/local_llm/evaluation/`, `results/llm_fusion/` and `results/final_deployment/` (relative to Phase3).
