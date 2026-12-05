# AI Usage Statement

**Project:** Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse  
**Application:** SarcasmLens  
**Course:** ARI 510, University of Michigan–Flint  
**Student:** Chaima Zaghouani

## 1. AI tools used

OpenAI ChatGPT was used through its web interface as an assistant during project development and as a zero-shot classification baseline. No paid inference API is required by the application. The exact ChatGPT model version and dates for the baseline experiment should be confirmed from the original experiment records; they are not asserted here.

## 2. Scope of AI assistance

| Activity | AI contribution |
|---|---|
| Software development | Assistance drafting, revising and debugging Python scripts for data processing, model training, evaluation, benchmarking and the Streamlit interface. |
| Experimental design | Suggestions for candidate architectures, augmentation strategies, evaluation metrics and model comparison. |
| Zero-shot baseline | Classification of 160 test conversations in 16 batches of 10 using a consistent prompt. These predictions were evaluated separately from trained classifiers. |
| Synthetic augmentation | Generation and AI-assisted revision of 194 sarcastic and 94 ambiguous examples. These are synthetic examples, not verified human-authored social-media comments. |
| Qualitative analysis | Assistance proposing error categories for 43 selected test examples. The AI-assisted interpretations remain pending human verification. |
| Documentation | Assistance with drafting, organization and formatting. |

## 3. Synthetic data and evaluation integrity

The original dataset contains 800 examples, divided into 640 training and 160 test examples. Synthetic augmentation was investigated separately using training variants of 834 and 928 examples. The original test set was not augmented. Structural and overlap checks were performed, but independent human validation of synthetic labels remains pending.

The final model selected for deployment, SarcasmLens V2, was trained using only the 640 original training examples. ChatGPT baseline predictions were not used as training labels for this model.

The final model selection was retrospective because test results had already been examined during development. Therefore, the reported test performance must not be interpreted as an independent estimate of generalization after model selection.

## 4. AI use in the application

SarcasmLens V2 uses a class-weighted Logistic Regression classifier with lexical, contextual and linguistic features. Live predictions are computed locally on the application server without calling ChatGPT or another generative AI service.

The fine-tuned mBERT fusion model and synthetic augmentation models are experimental alternatives, not the selected deployment model.

The application does not require a GPU, an external generative AI service or a paid inference API.

## 5. Supporting records

- `baselines/llm/zero_shot_prompt.txt`
- `baselines/llm/experiment_config.json`
- `baselines/llm/batch_manifest.csv`
- `results/llm/`
- `data/augmentation/processed/augmentation_provenance.csv`
- `results/augmentation/`
- `results/qualitative/private/manual_error_review_ai_assisted.csv`
- `results/final_selection/selection_decision.json`
- `docs/DATASET_CARD.md`
- `docs/MODEL_CARD.md`