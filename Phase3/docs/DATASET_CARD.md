# Dataset Card — Turkish–English Code-Switched Sarcasm

**Project:** SarcasmLens | Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse  
**Course:** ARI 510, University of Michigan–Flint  
**Author:** Chaima Zaghouani

## 1. Overview

The dataset supports three-class sarcasm classification of Turkish–English code-switched replies with their parent comments. The task distinguishes non-sarcastic, ambiguous, and sarcastic replies. Conversational context is provided to help interpret intended meaning rather than sentiment alone.

The project initially focused on fan discourse, particularly discussions involving television series, films, actors, characters, and storylines. However, the expanded corpus includes broader online discussions, and its representativeness of naturally occurring Turkish–English fan discourse has not been established.

## 2. Collection and Schema

The original corpus contains 800 conversation pairs: 772 associated with Reddit and 28 with YouTube, according to the recorded platform metadata.

The dataset was developed in two stages:

- **Pilot dataset:** 50 parent–reply pairs collected from Reddit and YouTube fan discussions.
- **Expanded dataset:** 800 parent–reply pairs, including the initial pilot examples, additional Reddit conversations, and synthetically adapted Turkish–English code-switched replies.

The original corpus therefore contains both naturally collected social-media material and synthetically adapted replies. Platform metadata identifies the source discussion and does not necessarily indicate that an adapted reply appeared verbatim on the original platform.

The collection workflow screened candidate replies for Turkish–English mixing within a sentence, parent–reply relationships, and source provenance. Complete row-level provenance and redistribution eligibility remain to be verified. The screening workflow alone does not establish that every record passed manual verification.

### Dataset Schema

| Field | Description |
|---|---|
| `id` | Unique sample identifier |
| `platform` | Recorded source platform |
| `parent_comment` | Conversational context preceding the reply |
| `reply` | Target text for sarcasm classification |
| `timestamp` | Recorded source timestamp |
| `language_mix` | Recorded language-mixing category |
| `label` / `ground_truth` | Individual annotation or consolidated target, depending on the file |
| `ambiguity_reason` | Annotator explanation, where supplied |

All original samples have the recorded `language_mix` value `Mixed`. This is dataset metadata rather than an independent verification of linguistic naturalness.

## 3. Annotation

### 3.1 Annotation Process

Five independent human annotators each labeled 800 samples using the Potato annotation interface, producing a total of 4,000 annotations.

Annotators were instructed to read the parent comment and reply, select the appropriate sarcasm label, and provide a reason when selecting the ambiguous category.

### 3.2 Annotation Labels

The operational class definitions are:

- **Non-sarcastic:** A literal or sincere reply. Negative sentiment alone does not establish sarcasm.
- **Ambiguous:** Insufficient or conflicting evidence to determine sarcastic intent confidently.
- **Sarcastic:** A reply whose intended meaning involves irony, mockery, mock praise, or a contrast with its apparent literal meaning.

When selecting the ambiguous category, annotators could identify the following reasons:

- Insufficient conversational context.
- Drama or character context needed.
- Unclear language or expression.
- Genuinely ambiguous tone.
- Other reasons.

The complete annotation instructions are available in [Annotation Guidelines](../../Annotation/Guidelines/Annotation_Guidelines.md).

### 3.3 Inter-Annotator Agreement

| Agreement measure | Value |
|---|---:|
| Number of annotators | 5 |
| Number of annotated samples | 800 |
| Total annotations | 4,000 |
| Mean pairwise Cohen's kappa | 0.1292 |
| Fleiss' kappa | 0.1277 |
| Observed agreement | 63.20% |
| Unanimous agreement (5/5) | 201 (25.13%) |
| Strong majority (4/5) | 325 (40.63%) |
| Weak majority (3/5) | 274 (34.25%) |
| Samples with annotator disagreement | 599 (74.88%) |
| Samples without a strict majority | 0 |

The low chance-corrected agreement indicates substantial uncertainty in the annotation task, reflecting the difficulty of interpreting sarcasm, conversational context, and bilingual expressions.

### 3.4 Ground-Truth Generation

The final ground-truth labels were established through strict majority voting across the five annotators.

All 800 samples received a strict majority label, and the consolidated labels match the majority vote for every sample.

These majority labels serve as operational classification targets rather than definitive evidence of the original speaker's intended meaning.

## 4. Original Distribution and Splits

### 4.1 Class Distribution

| Split | Non-sarcastic | Ambiguous | Sarcastic | Total |
|---|---:|---:|---:|---:|
| Train | 528 | 106 | 6 | 640 |
| Test | 132 | 26 | 2 | 160 |
| Public test | 66 | 13 | 1 | 80 |
| Private test | 66 | 13 | 1 | 80 |
| Overall | 660 | 132 | 8 | 800 |

The public and private test sets are subdivisions of the full test set, not additional records.

| Class | Samples | Percentage |
|---|---:|---:|
| Non-sarcastic | 660 | 82.50% |
| Ambiguous | 132 | 16.50% |
| Sarcastic | 8 | 1.00% |
| Total | 800 | 100.00% |

The dataset exhibits severe class imbalance, particularly for the sarcastic class.

### 4.2 Platform Distribution

| Split | Reddit | YouTube | Total |
|---|---:|---:|---:|
| Train | 615 | 25 | 640 |
| Test | 157 | 3 | 160 |
| Overall | 772 | 28 | 800 |

Reddit accounts for 96.50% of the recorded source platforms, while YouTube accounts for 3.50%.

These values describe source-platform metadata and do not establish that all replies were collected verbatim.

### 4.3 Dataset Integrity and Validation

The dataset audit found:

- No missing or blank original fields.
- No duplicate sample identifiers.
- No normalized reply overlap between the training and test sets.
- No normalized parent–reply pair overlap between the training and test sets.
- 21 shared normalized parent comments across the training and test sets.

New model experiments used three-fold grouped cross-validation on the original training samples, grouping examples by normalized parent comment to reduce context overlap between training and validation folds.

Original competition splits were preserved for reproduction.

The existing test set was repeatedly examined during the experimental process. Consequently, subsequent test results and the final deployment selection are retrospective rather than independent confirmation of generalization performance.

## 5. Synthetic Augmentation (Experimental Only)

### 5.1 Motivation

The original training dataset contains only six sarcastic samples, limiting the ability of supervised classifiers to learn minority-class patterns.

To investigate whether increasing minority-class representation could improve classification performance, four additional training dataset versions were developed during Phase 3.

### 5.2 Training Dataset Versions

| Dataset version | Non-sarcastic | Ambiguous | Sarcastic | Total | Additional Phase 3 samples |
|---|---:|---:|---:|---:|---:|
| V1 — Original training set | 528 | 106 | 6 | 640 | 0 |
| V2 — Sarcastic augmentation | 528 | 106 | 200 | 834 | 194 |
| V3 — Sarcastic and ambiguous augmentation | 528 | 200 | 200 | 928 | 288 |
| V4 — V3 plus SARC adaptations | 528 | 200 | 248 | 976 | 336 |
| V5 — V1 plus proposed sarcastic pairs | 528 | 106 | 96 | 730 | 90 |

Dataset version names are distinct from SarcasmLens deployment model version names.

The additional synthetic sample counts refer exclusively to Phase 3 augmentation and do not include synthetically adapted replies already present in the original corpus.

### 5.3 Synthetic Data Generation

The Phase 3 augmentation process produced:

- 194 additional sarcastic conversation pairs.
- 94 additional ambiguous conversation pairs.
- 288 additional synthetic conversation pairs in total.

These examples were AI-generated and AI-reviewed rather than collected from real social-media users. Independent human verification remains pending.

Synthetic rows are explicitly marked `Synthetic` in the platform field, and separate provenance records document their generation and revision.

V4 adds 48 AI-assisted bilingual adaptations of SARC source candidates to V3 (976 rows); source permissions and human label verification remain unresolved. V5 independently adds 90 proposed sarcastic pairs to V1 (730 rows): 30 user-provided bilingual replies and 60 AI-adapted replies, with user-reported source provenance not independently verified. These examples include everyday-domain conversations. Neither V4 nor V5 was used in the deployed model. The original test set remained unchanged. Additional counts across variants are not additive because V4 includes V3.

### 5.4 Augmentation Validation

The additional synthetic examples underwent:

- Structural and schema validation.
- Class-label consistency checks.
- Exact normalized overlap checks against the original training and test datasets.
- Internal duplicate checks.
- Character TF-IDF near-duplicate checks using a cosine similarity threshold of 0.85.

No near-duplicate pairs were flagged after revision under the implemented similarity checks.

These automated and AI-assisted checks do not establish semantic validity, linguistic naturalness, label correctness, or authenticity.

### 5.5 Experimental Use

Additional synthetic examples were restricted to training folds. Validation used original dataset samples only, and the original 160 test samples remained unchanged.

The final SarcasmLens V2 deployment model uses dataset V1, consisting of the 640 original training samples, without the additional Phase 3 synthetic augmentation.

## 6. Evaluation and Competition Context

### 6.1 Evaluation Metrics

Macro-F1 over all three classes is the primary evaluation metric because accuracy alone can be misleading given the majority-class proportion.

Additional evaluation metrics include:

- Accuracy.
- Weighted F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrices.
- Inference latency and model size for deployment comparisons.

### 6.2 Full-Test Model Comparison

All results below are based on the original full test set of 160 samples.

| Rank | Model | Full-test Macro-F1 |
|---:|---|---:|
| 1 | SarcasmLens V2 — Hybrid Logistic Regression | 52.27% |
| 2 | SarcasmLens V3 — mBERT Fusion | 49.21% |
| 3 | Jayden Farrell — Run 1 | 44.48% |
| 4 | Jayden Farrell — Run 2 | 43.96% |
| 5 | Jayden Farrell — Run 3 | 39.74% |
| 6 | Abdulhakim YM Abayu — Run 1 | 39.70% |
| 7 | Original Phase 2a TF-IDF Logistic Regression | 39.49% |
| 8 | Belhassen Khefacha — Run 3 | 39.07% |
| 9 | ChatGPT Zero-Shot — 160 Samples | 36.42% |
| 10 | Belhassen Khefacha — Run 1 | 31.88% |
| 11 | Majority Baseline | 30.14% |

Participant runs are reproduced implementations rather than verified original individual predictions. Available Kaggle leaderboard verification checks matched the reported scores to six decimal places.

Supporting results are available in [Competition Results](../results/competition/) and [Final Model Selection](../results/final_selection/).

### 6.3 Selected Model Performance

The selected SarcasmLens V2 model achieved:

| Metric | Value |
|---|---:|
| Full-test Macro-F1 | 52.27% |
| Accuracy | 81.25% |
| Non-sarcastic F1-score | 89.68% |
| Ambiguous F1-score | 17.14% |
| Sarcastic F1-score | 50.00% |

| Class | Correct predictions | Test support |
|---|---:|---:|
| Non-sarcastic | 126 | 132 |
| Ambiguous | 3 | 26 |
| Sarcastic | 1 | 2 |
| Overall | 130 | 160 |

Although the selected model achieved the highest observed full-test Macro-F1 among the compared models, its selection was retrospective.

Furthermore, the presence of only two sarcastic test samples is insufficient for reliable minority-class performance estimates.

## 7. Disagreement and Error Analysis

The relationship between human annotation disagreement and model classification errors was investigated using the six reproduced competition runs.

A common mistake was defined as a test sample incorrectly classified by at least four of the six reproduced participant runs.

| Analysis measure | Result |
|---|---:|
| Full test samples | 160 |
| Test samples with annotator disagreement | 118 |
| Common mistakes | 22 |
| Samples incorrectly classified by all six runs | 15 |
| Common mistakes with annotator disagreement | 17 |
| Common mistakes with unanimous annotation | 5 |

### Error Rates by Human Agreement

| Agreement category | Mean participant error rate |
|---|---:|
| Unanimous agreement (5/5) | 16.67% |
| Strong majority (4/5) | 12.12% |
| Weak majority (3/5) | 30.77% |

Weak-majority examples exhibited higher mean classification error rates than strong-majority examples.

However, these findings represent exploratory associations rather than causal or statistically established effects.

The qualitative error analysis investigated potential challenges involving:

- Literal versus intended meaning.
- Conversational context dependency.
- Annotation disagreement.
- Positive and negative sentiment confusion.
- Insufficient conversational context.
- Turkish–English code-switching.

AI-assisted qualitative error categories require independent human verification.

## 8. Intended Use and Limitations

### 8.1 Intended Use

The dataset is intended for:

- Educational natural language processing research.
- Experimental sarcasm classification.
- Turkish–English code-switching analysis.
- Context-aware text classification.
- Human annotation agreement analysis.
- Class imbalance and synthetic augmentation experiments.
- Comparison of traditional machine-learning and transformer-based approaches.

The dataset and associated models are not intended for moderation enforcement, profiling, harassment detection, or other high-stakes decisions.

### 8.2 Limitations

The following limitations should be considered when interpreting the experimental results:

- **Severe class imbalance:** Only eight of the 800 original samples are labeled sarcastic.
- **Limited minority-class evaluation:** The original test set contains only two sarcastic samples.
- **Low annotation agreement:** Chance-corrected agreement indicates substantial uncertainty in human sarcasm interpretation.
- **Original synthetic adaptations:** Some replies in the original corpus were synthetically adapted and may not fully reflect naturally occurring Turkish–English code-switching.
- **Additional synthetic augmentation:** The 288 Phase 3 synthetic examples were AI-generated and AI-reviewed, with independent human verification pending.
- **Platform imbalance:** Reddit substantially outnumbers YouTube.
- **Domain coverage:** The expanded corpus includes general online conversations beyond the initial fan-discourse focus.
- **Linguistic naturalness:** Some bilingual expressions may be repetitive or unnatural.
- **Shared conversational context:** Some normalized parent comments occur in both the original training and test sets.
- **Retrospective evaluation:** The original test set was examined during model development and deployment selection.
- **Uncertain speaker intent:** Majority-vote annotations do not necessarily establish the original speaker's intended meaning.
- **Uncalibrated probabilities:** Model probabilities should not be interpreted as guaranteed prediction reliability.

Further evaluation on independently collected, human-verified, and more balanced Turkish–English datasets is necessary to establish broader generalization performance.

## 9. Access, Privacy, and Licensing

Original online text may contain offensive language, personal information, or sensitive opinions.

Raw social-media text, individual annotation records, private prediction files, and source identifiers should not be publicly redistributed without appropriate review.

The existing project dataset license describes Creative Commons Attribution 4.0 International (CC BY 4.0) for project-created annotations and metadata.

This license does not relicense third-party Reddit or YouTube content. Synthetically adapted replies may also retain restrictions associated with their underlying source material.

Before public release, the following must be considered:

- Applicable platform terms.
- Original content creator rights.
- Attribution requirements.
- Dataset and model artifact redistribution permissions.
- Privacy and sensitive-content considerations.

Restricted materials should be provided privately to the course instructor where authorized.

No claim of completed redistribution permission review is made in this dataset card.

For additional licensing information, see [Dataset License](../../Dataset/LICENSE.md).

## 10. Supporting Materials

| Resource | Description |
|---|---|
| [Dataset Documentation](../../Dataset/) | Original dataset development, collection criteria, and licensing |
| [Annotation Documentation](../../Annotation/) | Annotation guidelines and workflow |
| [Annotation Results](../results/annotations/) | Aggregate inter-annotator agreement analysis |
| [Augmentation Results](../results/augmentation/) | Synthetic augmentation audits and experimental comparisons |
| [Competition Results](../results/competition/) | Reproduced competition runs and evaluation results |
| [Qualitative Analysis](../results/qualitative/) | Classification error analysis |
| [Final Model Selection](../results/final_selection/) | Deployment model comparison and selection rationale |
| [Model Card](MODEL_CARD.md) | Selected model architecture, performance, and limitations |
| [AI Statement](AI_STATEMENT.md) | Disclosure of AI assistance |
| [Credits](CREDITS.md) | Participant, dataset, software, and model acknowledgments |
| [Reproducibility Guide](REPRODUCIBILITY.md) | Experimental reproduction instructions |
| [User Guide](USER_GUIDE.md) | SarcasmLens application instructions |

---

**Dataset size:** 800 original conversation pairs.

**Annotation:** Five independent human annotators and 4,000 individual annotations.

**Experimental augmentation:** V2–V5 as described in Section 5; 288 initial AI-generated pairs plus separate V4 and V5 additions.

**Selected deployment training dataset:** V1 — 640 original training samples, without additional Phase 3 synthetic augmentation.

**Release status:** Prepared for academic submission. The original competition training inputs and labels, historical test inputs and solution labels, and processed augmentation datasets V2-V5 with provenance records are publicly available in the repository. Independent human verification of AI-assisted analyses and complete row-level provenance verification remain outstanding. Permission for the original dataset was reported by the project author; additional source-specific redistribution rights require confirmation.

## Original competition splits

The original competition files are now tracked in the public repository:

- [train.csv](../data/train.csv) — 640 labeled training examples.
- [test.csv](../data/test.csv) — 160 historical test inputs.
- [solution.csv](../data/solution.csv) — 160 ground-truth labels and competition split information.

Public availability does not establish source-level redistribution rights. The existing dataset license applies only to eligible project-created annotations and metadata; unresolved third-party rights remain subject to review.

## Published Augmentation Datasets

The additional Phase 3 training datasets (V2-V5) and
their provenance records are available in the repository.

| Dataset | Training samples | Additional samples | Source |
|---|---:|---:|---|
| V1 | 640 | 0 | Original training dataset |
| V2 | 834 | 194 | AI-generated sarcastic examples |
| V3 | 928 | 288 | AI-generated sarcastic and ambiguous examples |
| V4 | 976 | 336 | Synthetic examples and SARC-based adaptations |
| V5 | 730 | 90 | User-provided and AI-adapted examples |

Available resources:

- [Augmentation documentation](../data/augmentation/README.md)
- [V2 training dataset](../data/augmentation/processed/train_v2.csv)
- [V3 training dataset](../data/augmentation/processed/train_v3.csv)
- [V4 training dataset](../data/augmentation/v4/processed/train_v4.csv)
- [V5 training dataset](../data/augmentation/v5/processed/train_v5.csv)

All five datasets were checked for expected sample counts,
class distributions, consistent schemas and duplicate IDs.
All checks passed.

The additional examples have not undergone independent
five-annotator validation. Their labels remain experimental.

The original historical test set of 160 samples is unchanged.
The selected deployment model uses only the original 640
training samples without additional Phase 3 augmentation.

Raw external datasets, rejected candidates and intermediate
verification materials are excluded from public distribution.
