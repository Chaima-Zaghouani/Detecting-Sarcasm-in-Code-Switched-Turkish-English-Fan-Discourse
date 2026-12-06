# SarcasmLens

### Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse

**Chaima Zaghouani | ARI 510 | University of Michigan–Flint**

SarcasmLens is a research prototype for three-class sarcasm classification in Turkish–English conversations. It combines a reply with its parent comment to predict **non-sarcastic**, **ambiguous**, or **sarcastic** language. The project investigates annotation disagreement, class imbalance, contextual information, multilingual representations and the trade-off between predictive performance and deployment cost.

## Application

**Public Streamlit application:** [Open SarcasmLens](https://sarcasmlens.streamlit.app) (verified December 6, 2026).

The local application provides conversation input, example conversations, predicted labels, estimated class probabilities, linguistic indicators and evaluation information. No paid API or GPU is required for inference. Probabilities are uncalibrated; linguistic indicators are not causal explanations. This is a research demonstration, not a reliable moderation or intent-detection system.

### Quick start

Requirements: Git and Python 3.12.

From the repository root, using Windows PowerShell:

```powershell
cd Phase3
py -3.12 -m venv .venv_deploy
.\.venv_deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_deploy\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

On Linux/macOS, use the following equivalent commands (not independently tested):

```bash
cd Phase3
python3.12 -m venv .venv_deploy
./.venv_deploy/bin/python -m pip install -r requirements.txt
./.venv_deploy/bin/python -m streamlit run app.py --server.port 8501
```

Once Streamlit has started successfully, open `http://localhost:8501` in your browser. Keep the terminal running while using the application.

The localhost address is only accessible on the computer running Streamlit. If the local server is stopped, the address will not work.

The model artifact `models/sarcasmlens_v2.joblib` and its metadata must be available. Use only trusted model artifacts; joblib deserialization is unsafe for untrusted files.

Package versions are pinned in `requirements.txt`. No model retraining is required for inference when the required artifacts are available.

For immediate access without local installation, use the [public SarcasmLens application](https://sarcasmlens.streamlit.app/).

Enter an optional parent comment and a required reply, then select **Analyze conversation**. The Detector, Dataset, Evaluation, Model Comparison and About sections provide additional information. Avoid submitting identifying or sensitive information.

| Button | Reference label | Observed prediction | Estimated confidence |
|---|---|---|---:|
| Non-sarcastic | non-sarcastic (illustrative) | non-sarcastic | 98.2% |
| Ambiguous | ambiguous (illustrative) | ambiguous | 55.6% |
| Sarcastic | sarcastic (selected historical test item) | sarcastic | 65.8% |
| Challenging example | sarcastic (illustrative) | non-sarcastic | 99.9% |

Examples were selected after inspecting predictions, not sampled independently. The historical example contains strong language and sensitive accident-related content and is outside fan discourse. Without its parent context, the model predicts ambiguous (64.9%). All 30 newly authored sarcastic examples in the 60-example demonstration set were missed, as were 200 additional authored sarcastic combinations. These are illustrative stress tests, not human-verified generalization estimates.

## Dataset and annotation

The original dataset contains 800 Turkish–English conversation pairs based on Reddit and YouTube discussions, including synthetically adapted replies as documented in Phase 1. These adaptations are distinct from the 288 AI-generated Phase 3 augmentation examples. The project targets fan discourse; the collected corpus also includes broader discussion topics, limiting domain-specific conclusions. Five annotators assigned one of three labels, with strict majority voting used for the final labels.

| Class | Train | Test | Total |
|---|---:|---:|---:|
| Non-sarcastic | 528 | 132 | 660 |
| Ambiguous | 106 | 26 | 132 |
| Sarcastic | 6 | 2 | 8 |
| Total | 640 | 160 | 800 |

There are 772 Reddit and 28 YouTube samples. The test set comprises 80 public and 80 private competition samples. Each split contains only one sarcastic example. No exact reply or conversation-pair overlap was identified between train and test, but 21 normalized parent comments are shared.

Across 4,000 annotations, observed agreement was 63.20%, mean pairwise Cohen's kappa was 0.1292 and Fleiss' kappa was 0.1277. Only 201 samples (25.13%) were unanimous. All 800 official labels matched the strict majority. The low chance-corrected agreement reflects substantial labeling uncertainty.

## Research methodology

1. Audit data integrity, class distributions and split overlap.
2. Reproduce six participant competition runs and the original ML baseline; evaluate on the complete original test set.
3. Evaluate a manual ChatGPT zero-shot baseline on all 160 test inputs using 16 batches of ten, without a paid API.
4. Analyze common model errors and annotation disagreement.
5. Investigate synthetic augmentation, contextual TF-IDF, frozen multilingual embeddings, fine-tuning and hybrid feature fusion.
6. Compare predictive performance and local CPU cost; select the deployment model.

New model experiments use three grouped validation folds over original training data, grouping normalized parent comments. Synthetic samples are added only to training folds, with validation overlap checks. The original test set is unchanged. Earlier test results informed later experimentation; final test comparisons are retrospective, not independent estimates of future performance.

## Competition and baseline results

Macro-F1 is the primary metric, computed over all three labels. Participant runs are reproductions, not recovered original submissions. Six available leaderboard checks matched reported scores to six decimal places; this does not establish exact original prediction identity.

| Model | Full-test Macro-F1 |
|---|---:|
| **SarcasmLens V2 — hybrid LR** | **52.27%** |
| SarcasmLens V3 — mBERT fusion LR | 49.21% |
| Jayden Farrell — run 1 | 44.48% |
| Jayden Farrell — run 2 | 43.96% |
| Jayden Farrell — run 3 | 39.74% |
| Abdulhakim YM Abayu — run 1 | 39.70% |
| Original Phase 2a TF-IDF LR | 39.49% |
| Belhassen Khefacha — run 3 | 39.07% |
| ChatGPT zero-shot (160 inputs) | 36.42% |
| Belhassen Khefacha — run 1 | 31.88% |
| Majority baseline | 30.14% |

The original ML baseline reproduced all 160 original predictions. The original 50-input ChatGPT experiment and the new 160-input experiment are separate evaluations. The new ChatGPT run detected both sarcastic examples but produced 25 false sarcastic predictions. Exact ChatGPT model version and evaluation date still require confirmation from experiment records.

## Augmentation and architecture experiments

| Training dataset | Non-sarcastic | Ambiguous | Sarcastic | Total |
|---|---:|---:|---:|---:|
| V1 original | 528 | 106 | 6 | 640 |
| V2 augmented | 528 | 106 | 200 | 834 |
| V3 augmented | 528 | 200 | 200 | 928 |
| V4 augmented | 528 | 200 | 248 | 976 |
| V5 augmented | 528 | 106 | 96 | 730 |

The added 194 sarcastic and 94 ambiguous examples are **AI-generated synthetic text**, not collected human posts. Structural and similarity checks were performed; independent human verification remains pending. Dataset version names above are distinct from deployment model version names. The selected deployment model uses only original training data.

| Candidate | Mean grouped CV Macro-F1 |
|---|---:|
| Reply-only TF-IDF LR, original | 37.03% |
| Reply-only TF-IDF LR, augmented V2 | 34.92% |
| Reply-only TF-IDF LR, augmented V3 | 30.19% |
| Optimized reply-only LR | 37.62% |
| Frozen XLM-R LR, augmented V2 | 34.88% |
| Fine-tuned mBERT, original | 36.55% |
| Fine-tuned XLM-R, original | 35.64% |
| Hybrid SVM, original | 45.42% |
| Hybrid LR, original (SarcasmLens V2) | 45.36% |
| Exploratory mBERT fusion LR | 46.90% |
| Fixed-five-epoch mBERT fusion LR (SarcasmLens V3) | 47.02% |

The fixed-epoch experiment avoids selecting encoder checkpoints using the outer validation fold. It still reuses previously examined folds, so it is not independent confirmation. Synthetic augmentation did not consistently improve performance. The initial hybrid SVM finalist was selected by CV before test evaluation; its full-test Macro-F1 was 35.21%.

V4 adds 48 AI-assisted bilingual adaptations of SARC source candidates to V3 (976 rows); source permissions and human label verification remain unresolved. V5 independently adds 90 proposed sarcastic pairs to V1 (730 rows): 30 user-provided bilingual replies and 60 AI-adapted replies, with user-reported source provenance not independently verified. These examples include everyday-domain conversations. Neither V4 nor V5 was used in the deployed model. The original test set remained unchanged. Additional counts across variants are not additive because V4 includes V3.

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

## Selected architecture

```mermaid
flowchart TD
    A[Parent comment and reply] --> B[Reply word and character TF-IDF]
    A --> C[Parent word and character TF-IDF]
    A --> D[26 linguistic features]
    B --> E[Weighted feature concatenation]
    C --> E
    D --> E
    E --> F[Class-weighted logistic regression]
    F --> G[Three-class prediction and estimated probabilities]
    G --> H[Streamlit interface]
```

Reply, context and linguistic feature blocks have weights 1.0, 0.5 and 0.25 respectively. Linguistic cues include sentiment contrast, irony markers, intensifiers, punctuation, selected emojis and bilingual dictionary cues. V3 additionally uses 768-dimensional masked-mean, L2-normalized mBERT embeddings from a five-epoch fine-tuned encoder.

## Final model selection

| Metric | V2 (selected) | V3 |
|---|---:|---:|
| Mean CV Macro-F1 | 45.36% | 47.02% |
| Full-test Macro-F1 | 52.27% | 49.21% |
| Accuracy | 81.25% | 77.50% |
| Weighted F1 | 77.40% | 74.37% |
| Public Macro-F1 | 37.19% | 31.68% |
| Private Macro-F1 | 56.14% | 55.66% |
| Mean CPU latency | 3.64 ms | 149.13 ms |
| P95 CPU latency | 5.23 ms | 190.92 ms |
| Loading time | 1.00 s | 7.67 s |
| Artifact size | 2.34 MiB | 683.64 MiB |
| Sampled peak process RSS | 194.12 MiB | 1,480.80 MiB |

V2 is selected retrospectively because it achieves 3.07 percentage points higher observed test Macro-F1, 41 times faster mean CPU inference and approximately 292 times smaller artifacts than V3. Both models correctly classify 124 test inputs; V2 alone correctly classifies six, V3 alone none, and both miss 30. V3 remains a research candidate, not a deployment dependency.

CPU measurements use Windows, Python 3.12.10, one thread, 100 original training inputs, ten warmups and 300 timed single-input predictions per model. V3 uses CPU FP32. Loading includes imports and checksum verification; the OS cache was not cleared. RSS is sampled every 10 ms. These are local measurements, not hosted response times.

### Selected model per-class test performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Non-sarcastic | 84.56% | 95.45% | 89.68% | 132 |
| Ambiguous | 33.33% | 11.54% | 17.14% | 26 |
| Sarcastic | 50.00% | 50.00% | 50.00% | 2 |

V2 correctly classifies 130/160 samples. Its sarcastic F1 represents just one correct sarcastic prediction and must not be interpreted as robust detection performance.

## Error analysis and limitations

Among the six reproduced participant runs, 22 test inputs were missed by at least four models and 15 were missed by all six. Seventeen of the 22 common mistakes involved annotator disagreement. Weak-agreement samples had higher observed error rates than strong-agreement samples, but exploratory association tests did not establish statistical significance. AI-assisted qualitative review identified potential issues involving literal versus intended meaning, context dependency, sentiment confusion and annotation disagreement; human verification remains pending.

Limitations include severe class imbalance, limited domain coverage, low annotation agreement, shared parent contexts across original splits, repeated validation and test examination, uncalibrated probabilities, and poor ambiguous-class recall. The model should not be used for consequential moderation, profiling or automated judgments about speakers. Social media text may contain offensive or sensitive language.

## Reproducibility and repository organization

```text
Phase3/
  app.py                     Streamlit interface
  assets/                    Application styling
  .streamlit/                Application configuration
  src/                       Training, evaluation and inference
  competition/               Participant reproduction scripts
  baselines/                  ML and manual LLM baseline workflows
  data/                       Original competition splits and augmentation workflows
  models/                     Model artifacts (release subject to permission)
  results/                    Aggregate experimental results
  docs/                       Project documentation
  tests/                      Test directory
  requirements.txt            Pinned deployment dependencies
  requirements-research.txt   Research environment snapshot
  requirements-gpu.txt        GPU environment snapshot
```

Key research commands (run from Phase3 with authorized data and the appropriate environment):

```powershell
python src/data_audit.py
python competition/evaluate_submissions.py
python src/annotation_analysis.py
python baselines/reproduce_baselines.py
python baselines/llm/evaluate_llm.py
python src/train_hybrid_models.py
python src/validate_fusion_fixed_epochs.py
python src/train_final_fusion_model.py
python src/benchmark_final_fusion.py
python src/evaluate_final_fusion.py
python src/finalize_model_selection.py
```

These are key stages, not a complete fresh-run pipeline: participant predictions, annotation files, manual LLM responses, augmentation inputs, grouped folds and earlier checkpoints are prerequisites for relevant stages. GPU experiments require a compatible CUDA environment. The Windows environment snapshots are not guaranteed portable. Detailed reproduction instructions are available in the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Documentation and release status

- [DATASET_CARD](docs/DATASET_CARD.md)
- [MODEL_CARD](docs/MODEL_CARD.md)
- [AI_STATEMENT](docs/AI_STATEMENT.md)
- [USER_GUIDE](docs/USER_GUIDE.md)
- [REPRODUCIBILITY](docs/REPRODUCIBILITY.md)
- [CREDITS](docs/CREDITS.md)

The local application and selected model have passed static loader, local inference and artifact integrity checks. Public hosting and hosted latency measurement are complete; external user testing and permission review remain pending.

Hosted benchmark (December 6, 2026): Chromium automation, three excluded warmups, five repetitions for each of four selected examples (20 timed requests). Server inference mean 13.87 ms, median 12.44 ms, p95 19.08 ms; browser click-to-metric-read mean 285.51 ms, median 253.01 ms, p95 362.42 ms. Browser timing includes automation, network and UI update, not full rendering or cold start. All 20 predictions matched the expected deployed outputs; this is a consistency check, not independent accuracy. See `results/hosted_benchmark/` (relative to Phase3).

## Contributions, credits and responsible release

This is a solo ARI 510 project by Chaima Zaghouani. Credit is due to the five annotators, competition participants Jayden Farrell, Abdulhakim YM Abayu and Belhassen Khefacha, the original content creators, and the developers of the open-source libraries and pretrained models used. ChatGPT assisted with code, synthetic augmentation, qualitative analysis and documentation; see the [AI usage statement](docs/AI_STATEMENT.md).

Project-created annotations and metadata are described under CC BY 4.0 in the existing dataset license; this does not relicense third-party Reddit or YouTube text. Original project software is offered under the [MIT License](../LICENSE), within its stated scope. The [model licensing notice](models/LICENSE.md) grants no additional model redistribution license; model and third-party release permissions remain subject to review. Do not publish raw restricted data, individual annotations, participant submissions, private predictions or unreviewed model artifacts. TF-IDF vocabularies can retain fragments of training text. A separate minimal deployment repository is recommended after permission review. Existing tracked files and Git history must also be reviewed; `.gitignore` alone does not remove them.

Repository: https://github.com/Chaima-Zaghouani/Detecting-Sarcasm-in-Code-Switched-Turkish-English-Fan-Discourse

## Original competition splits

The original competition files are now tracked in the public repository:

- [train.csv](data/train.csv) — 640 labeled training examples.
- [test.csv](data/test.csv) — 160 historical test inputs.
- [solution.csv](data/solution.csv) — 160 ground-truth labels and competition split information.

Public availability does not establish source-level redistribution rights. The existing dataset license applies only to eligible project-created annotations and metadata; unresolved third-party rights remain subject to review.

## Augmentation Dataset Access

The training datasets V1-V5, augmentation methodology,
class distributions, provenance records and verification
limitations are documented in the
[Augmentation Dataset README](data/augmentation/README.md).

The additional datasets are provided for research
reproducibility. The selected deployment model uses
the original 640 training samples without additional
Phase 3 augmentation.
