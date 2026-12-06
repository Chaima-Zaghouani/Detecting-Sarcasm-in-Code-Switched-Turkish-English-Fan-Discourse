# Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse

ARI 510 project on sarcasm detection in Turkish–English code-switched online discourse, with an initial focus on fan discussions.

## SarcasmLens — Final application

SarcasmLens predicts **non-sarcastic**, **ambiguous**, or **sarcastic** replies using an optional parent comment. The selected model is Hybrid Logistic Regression (V2), achieving **52.27% retrospective test Macro-F1** and **81.25% accuracy**, with a model size of **2.34 MiB**. Mean inference latency is **3.64 ms** in a controlled local CPU benchmark and **13.87 ms** on the deployed server (20 timed requests).

No GPU or paid inference API is required. SarcasmLens is a research and educational prototype, not a reliable automated moderation system or a tool for high-stakes decisions about individuals.

**Content warning:** The dataset and example conversations may contain offensive language or sensitive topics. Confidence scores are uncalibrated model probabilities, not guarantees of correctness.

### Main resources

- [Live application](https://sarcasmlens.streamlit.app/) (verified December 6, 2026)
- [Kaggle competition leaderboard](https://www.kaggle.com/competitions/turkish-english-code-switched-sarcasm-detection/leaderboard)
- [User guide](Phase3/docs/USER_GUIDE.md)
- [Phase 3 technical README](Phase3/README.md)
- [Dataset card](Phase3/docs/DATASET_CARD.md) and [Model card](Phase3/docs/MODEL_CARD.md)
- [Reproducibility guide](Phase3/docs/REPRODUCIBILITY.md)
- [AI usage statement](Phase3/docs/AI_STATEMENT.md) and [Credits](Phase3/docs/CREDITS.md)
- [Augmentation datasets and provenance](Phase3/data/augmentation/README.md)

## Quick Start

### Option 1 — Use the public application

Open [SarcasmLens](https://sarcasmlens.streamlit.app/). No installation is required. Enter an optional parent comment and a Turkish–English code-switched reply, or select a predefined example, then click **Analyze conversation**. The application returns a readable label, confidence, class probabilities and inference time. See the [User Guide](Phase3/docs/USER_GUIDE.md) for interpretation and troubleshooting.

### Option 2 — Run locally

Requirements: Git and Python 3.12. The following commands use Windows PowerShell and assume the authorized trained model and its metadata are present in `Phase3/models/`. See the [technical README](Phase3/README.md) for artifact requirements if they are missing.

```powershell
git clone https://github.com/Chaima-Zaghouani/Detecting-Sarcasm-in-Code-Switched-Turkish-English-Fan-Discourse.git
cd Detecting-Sarcasm-in-Code-Switched-Turkish-English-Fan-Discourse/Phase3
py -3.12 -m venv .venv_deploy
.\.venv_deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_deploy\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Once Streamlit has started successfully, open `http://localhost:8501` in your browser. Keep the terminal running while using the application.

The localhost address is only accessible on the computer running Streamlit. If the local server is stopped, the address will not work.

Package versions are pinned in `Phase3/requirements.txt`. No model retraining is needed for inference when the required artifacts are available.

For immediate access without installation, use the [public SarcasmLens application](https://sarcasmlens.streamlit.app/).

Existing raw data and annotation records require redistribution review; their presence in Git does not establish permission to publish them. The annotation interface link below is historical and its current availability has not been verified.

## Overview

This project investigates sarcasm detection in **Turkish–English code-switched online discourse**, particularly conversations involving television series, films, actors, characters, and storylines.

Sarcasm can be challenging to identify because its interpretation often depends on conversational context, tone, irony, emojis, and cultural references. Code-switching introduces an additional challenge because meaning may be expressed across two languages within the same conversation.

The project began with naturally occurring Turkish–English fan discussions collected from Reddit and YouTube. The dataset was subsequently expanded using additional Reddit conversations and synthetically adapted Turkish–English code-switched replies.

The goal of this project is to use a **human-annotated dataset** and evaluate machine-learning approaches for automatically detecting sarcasm in Turkish–English code-switched text.

## Phase 1: Dataset and Annotation

The first phase of the project focuses on dataset development and validation of the human annotation process.

An initial pilot dataset of **50 parent–reply pairs** was collected from online fan discourse:

- **YouTube:** 28 pairs (56%)
- **Reddit:** 22 pairs (44%)

Following the pilot, the dataset was expanded to **800 parent–reply pairs**:

- **Reddit:** 772 pairs (96.5%)
- **YouTube:** 28 pairs (3.5%)

The expanded dataset includes the initial pilot examples and additional conversational data. Some of the additional replies were synthetically adapted to incorporate Turkish–English code-switching.

Each instance consists of:

1. A **parent comment** providing conversational context.
2. A **reply** serving as the target text for sarcasm annotation.
3. Basic metadata, including the source platform, timestamp, and language-mixing category.

The existing repository contains (redistribution permission remains unresolved) [`Dataset/unlabeled_data.csv`](Dataset/unlabeled_data.csv).

No sarcasm labels were assigned during data collection or dataset expansion. The expanded dataset has subsequently been annotated by five independent human annotators, with their responses stored separately.

## Dataset Development

The dataset was developed in two stages.

### Pilot Dataset

The initial 50-example pilot dataset was assembled from Reddit and YouTube discussions related to Turkish television series, films, actors, characters, and storylines.

The pilot was used to test the annotation guidelines, annotation interface, and classification task.

### Expanded Dataset

Following the pilot, the dataset was expanded to **800 parent–reply pairs**.

Additional Reddit conversations were incorporated, and Turkish–English code-switching adaptations were created for part of the expanded dataset.

The expanded data therefore includes both collected social-media material and synthetically adapted replies. The platform metadata refers to the source discussion and does not necessarily indicate that the modified bilingual reply appeared verbatim on the original platform.

The expanded dataset also includes broader conversational topics beyond television and fan discourse.

The dataset was checked for structural consistency, duplicate instances, missing fields, and identified language-mixing issues. However, automatic checks do not establish that every synthetically adapted example is fully natural, and annotators may flag unclear or unnatural expressions.

Detailed information is available in [`Dataset/README.md`](Dataset/README.md).

## Annotation Labels

Each reply is classified into one of three categories:

- **Sarcastic (1)** — the reply expresses sarcasm, irony, mock praise, or a meaning that contrasts with its literal wording.
- **Non-sarcastic (0)** — the reply communicates its intended meaning without sarcasm.
- **Ambiguous / Uncertain (U)** — there is insufficient evidence to confidently determine whether the reply is sarcastic.

When **Ambiguous / Uncertain** is selected, annotators also identify the main reason for uncertainty:

- Insufficient conversational context
- Drama/character context needed
- Language/expression unclear
- Tone genuinely ambiguous
- Other

The presence of Turkish expressions, negative sentiment, or emotional language alone is not considered sufficient evidence of sarcasm.

## Annotation Interface

The annotation interface was developed using **Potato**.

Annotators independently:

1. Read the parent comment and reply.
2. Select one sarcasm label.
3. If **Ambiguous / Uncertain** is selected, identify the main reason for uncertainty.
4. Complete the assigned examples without searching online for additional context.

The historical annotation interface was hosted online for independent annotation (current availability unverified):

**Annotation Interface:** https://detecting-sarcasm-in-code-switched.onrender.com

## Internal Pilot

The complete 50-item pilot dataset was internally annotated to test the annotation guidelines and interface.

The internal pilot produced:

- **Sarcastic:** 19
- **Non-sarcastic:** 18
- **Ambiguous / Uncertain:** 13

These internal annotations were used to evaluate the annotation setup and are **not considered final ground-truth labels**.

Final ground-truth labels were established by strict majority voting across five annotators.

## Expanded Dataset Annotation

The expanded dataset contains **800 parent–reply pairs**. Five independent human annotators have annotated these instances using the Potato interface, according to the project annotation guidelines.

Each annotator's responses are maintained in a separate CSV file in [`Dataset/labeled_data/`](Dataset/labeled_data/):

- [`labeled_data_annotator1.csv`](Dataset/labeled_data/labeled_data_annotator1.csv)
- [`labeled_data_annotator2.csv`](Dataset/labeled_data/labeled_data_annotator2.csv)
- [`labeled_data_annotator3.csv`](Dataset/labeled_data/labeled_data_annotator3.csv)
- [`labeled_data_annotator4.csv`](Dataset/labeled_data/labeled_data_annotator4.csv)
- [`labeled_data_annotator5.csv`](Dataset/labeled_data/labeled_data_annotator5.csv)

Each CSV preserves the original dataset columns and adds `label` and `ambiguity_reason`. The labels are `sarcastic`, `non-sarcastic`, and `ambiguous`. The ambiguity reason is recorded for replies labeled `ambiguous` and left empty otherwise.

The annotation interface uses **Potato**, and annotation records are backed up to a private Hugging Face dataset repository before export and conversion to CSV. The individual files preserve each annotator's judgments for agreement analysis.

The subsequent analysis included:

1. Calculate pairwise Cohen's kappa and overall Fleiss' kappa across the five annotators.
2. Examine disagreements and ambiguous examples.
3. Review examples flagged for unclear or unnatural language mixing.
4. Establish final ground-truth labels for model development and evaluation.

The original unlabeled file remains unchanged. Final consensus labels were established separately; all 800 official labels matched strict majority voting.

For full details, see [`Dataset/labeled_data/README.md`](Dataset/labeled_data/README.md).

## Dataset Documentation

Detailed dataset documentation is available in the [`Dataset`](Dataset/) directory:

- [`pilot_data.csv`](Dataset/pilot_data.csv) — initial 50-item pilot dataset
- [`unlabeled_data.csv`](Dataset/unlabeled_data.csv) — expanded 800-item unlabeled dataset
- [`labeled_data/`](Dataset/labeled_data/) — five annotator CSV files (800 instances each)
- [`labeled_data/README.md`](Dataset/labeled_data/README.md) — annotation file structure, labels, and ambiguity reasons
- [`README.md`](Dataset/README.md) — dataset documentation and expansion methodology
- [`Data_Collection_Criteria.md`](Dataset/Data_Collection_Criteria.md) — inclusion and exclusion criteria
- [`LICENSE.md`](Dataset/LICENSE.md) — dataset licensing information

The expanded dataset includes both collected and synthetically adapted examples. The distinction between these sources is documented to support transparent interpretation of the dataset and its limitations.

## Annotation Documentation

Annotation materials are available in the [`Annotation`](Annotation/) directory:

- [`README.md`](Annotation/README.md) — annotation overview and file locations
- [`Annotation_Guidelines.md`](Annotation/Guidelines/Annotation_Guidelines.md) — complete annotation guidelines
- [`config.yaml`](Annotation/Interface/config.yaml) — Potato annotation configuration
- [`Dockerfile`](Annotation/Interface/Dockerfile) — deployment configuration
- [`requirements.txt`](Annotation/Interface/requirements.txt) — additional deployment requirements

## Proposal

Project proposal materials are available in the [`Proposal`](Proposal/) directory:

- [`Original_Proposal.docx.pdf`](Proposal/Original_Proposal.docx.pdf) — original project proposal
- [`Updated_Proposal.docx.pdf`](Proposal/Updated_Proposal.docx.pdf) — updated project proposal
- [`Changes_from_Proposal.md`](Proposal/Changes_from_Proposal.md) — summary of changes made after proposal feedback

## Project Workflow

The overall project workflow is:

**Data Collection → Annotation Guidelines → Pilot Dataset → Annotation Interface → Internal Pilot → Dataset Expansion (800 Examples) → Independent Human Annotation (5 Annotators) → Inter-Annotator Agreement → Disagreement Resolution → Ground-Truth Labels → Modeling and Evaluation**

## Phase 2 and Phase 3: Modeling and Evaluation

The project evaluated TF-IDF baselines, six reproduced competition runs, ChatGPT zero-shot classification, contextual models, synthetic augmentation, multilingual embeddings, fine-tuned mBERT and XLM-R, and hybrid feature fusion. See [Phase 3 technical README](Phase3/README.md) for the full methodology and results.

| Model | Full-test Macro-F1 |
|---|---:|
| SarcasmLens V2 — Hybrid Logistic Regression | 52.27% |
| SarcasmLens V3 — fine-tuned mBERT fusion | 49.21% |
| Best reproduced competition run | 44.48% |
| Original Phase 2a ML baseline | 39.49% |
| ChatGPT zero-shot | 36.42% |
| Majority baseline | 30.14% |

Five annotators produced 4,000 judgments. Fleiss' kappa was 0.1277; 599 examples had disagreement. The 640/160 train/test split contains only six/two sarcastic examples respectively. Phase 3 investigated 288 additional AI-generated training examples separately; the selected model uses only the original 640 training examples, which may include Phase 1 adaptations. The test set was repeatedly examined, so model selection and reported test performance are retrospective.

V4 adds 48 AI-assisted bilingual adaptations of SARC source candidates to V3 (976 rows); source permissions and human label verification remain unresolved. V5 independently adds 90 proposed sarcastic pairs to V1 (730 rows): 30 user-provided bilingual replies and 60 AI-adapted replies, with user-reported source provenance not independently verified. These examples include everyday-domain conversations. Neither V4 nor V5 was used in the deployed model. The original test set remained unchanged. Additional counts across variants are not additive because V4 includes V3.

Hosted benchmark (December 6, 2026): Chromium automation, three excluded warmups, five repetitions for each of four selected examples (20 timed requests). Server inference mean 13.87 ms, median 12.44 ms, p95 19.08 ms; browser click-to-metric-read mean 285.51 ms, median 253.01 ms, p95 362.42 ms. Browser timing includes automation, network and UI update, not full rendering or cold start. All 20 predictions matched the expected deployed outputs; this is a consistency check, not independent accuracy. See [hosted benchmark results](Phase3/results/hosted_benchmark/).

## Dataset Limitations

The following limitations are relevant to the expanded dataset:

- Some code-switched replies were synthetically adapted rather than naturally produced by bilingual social-media users.
- The expanded dataset includes general Reddit conversations beyond the original fan-discourse focus.
- Reddit examples substantially outnumber YouTube examples.
- Some Turkish expressions may be repeated across multiple examples.
- Comment lengths vary considerably.
- Linguistic naturalness and annotation ambiguity require human review.

These limitations should be considered when interpreting annotation agreement and model performance.

## Repository Structure

```text
README.md
Proposal/       # Original and revised proposals
Annotation/     # Guidelines and annotation interface
Dataset/        # Dataset documentation and existing records
Phase3/         # Application, research scripts, results and documentation
```

## Current Status

Dataset development, five-annotator labeling, agreement analysis, majority-vote labels, baseline reproduction, model training, evaluation and local application testing are complete. Public hosting and hosted latency measurement are complete. External user testing and release permission review remain pending.

## Original competition splits

The original competition files are now tracked in the public repository:

- [train.csv](Phase3/data/train.csv) — 640 labeled training examples.
- [test.csv](Phase3/data/test.csv) — 160 historical test inputs.
- [solution.csv](Phase3/data/solution.csv) — 160 ground-truth labels and competition split information.

Public availability does not establish source-level redistribution rights. The existing dataset license applies only to eligible project-created annotations and metadata; unresolved third-party rights remain subject to review.

## License

Original project software is offered under the [MIT License](LICENSE), limited to material the author has authority to license. The trained model has a separate [licensing notice](Phase3/models/LICENSE.md); no additional redistribution license is granted for the model.

Project-created annotations and metadata are licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0) License**.

Original comment text collected from YouTube and Reddit is not relicensed under CC BY 4.0 and remains subject to the applicable platform terms and the rights of the original content creators.

Synthetic adaptations may also retain rights and restrictions associated with the underlying source material.

See [`Dataset/LICENSE.md`](Dataset/LICENSE.md) for complete licensing information.

## Project Information

**Course:** ARI 510 — Fall 2026  
**Institution:** University of Michigan–Flint  
**Student:** Chaima Zaghouani

**Project:** Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse
