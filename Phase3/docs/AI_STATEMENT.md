# Generative AI Use Statement

**Project:** SarcasmLens — Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse  
**Student:** Chaima Zaghouani  
**Course:** ARI 510 — Fall 2026  
**Institution:** University of Michigan–Flint  
**Assignment:** Phase 3 — From Leaderboard to Usable System  
**Generative AI Tool Used:** ChatGPT (OpenAI)

## Generative AI Usage

| Phase | Used AI? | How (mode + what I asked) | How I checked / corrected / overrode it |
|---|---|---|---|
| Planning & Understanding | Yes | **Information, Creation, Advice / Feedback:** I used ChatGPT to understand the Phase 3 assignment requirements, organize the project workflow, identify suitable machine learning and deep learning approaches, investigate class imbalance strategies, and plan the application development and deployment. I also requested explanations of evaluation metrics, model architectures, feature extraction, and validation strategies. | I compared the suggested workflow with the instructor's assignment requirements. I selected the experiments, evaluation methods, and deployment approach based on the project objectives, available computational resources, and practical constraints. |
| Coding and Debugging | Yes | **Creation, Information, Advice / Feedback:** I used ChatGPT to generate, revise, explain, and debug Python scripts for dataset processing, competition reproduction, baseline evaluation, data augmentation, model training, feature extraction, model comparison, latency benchmarking, and Streamlit application development. I also requested assistance with Python environments, dependencies, GPU configuration, GitHub integration, and deployment errors. | I executed the scripts locally, inspected terminal outputs, checked generated files, and compared reproduced competition results against available leaderboard scores. I tested model loading, inference, input validation, and application functionality. When errors occurred, I provided the corresponding error messages, requested corrections, and reran the scripts. I also tested the publicly deployed application and measured its inference latency. |
| Analysis & Interpretation | Yes | **Creation, Information, Advice / Feedback:** I used ChatGPT to assist with interpreting evaluation metrics, confusion matrices, annotation disagreement, classification errors, class imbalance, augmentation experiments, and model-selection trade-offs. ChatGPT was also evaluated as a zero-shot classification baseline on the complete 160-example test set. Additionally, it assisted in generating synthetic training examples, adapting bilingual replies, and developing qualitative error-analysis categories. | I calculated quantitative results using executable Python scripts and official ground-truth labels rather than relying on AI-generated numerical claims. I compared models using Macro-F1, accuracy, class-level performance, inference latency, and model size. I preserved the original test set and documented the retrospective nature of model selection. Synthetic and AI-assisted examples were documented separately, including outstanding human verification and source-provenance limitations. AI-assisted qualitative interpretations were not treated as independently human-verified findings. The final deployed model was trained using the original 640 training examples without additional Phase 3 augmentation. |
| Report Writing, Formatting, Editing | Yes | **Creation, Information, Advice / Feedback:** I used ChatGPT to draft, revise, organize, and proofread the project README, dataset card, model card, user guide, reproducibility documentation, application content, presentation slides, and presentation speech. I also requested feedback on scientific transparency, technical documentation, repository organization, and alignment with the instructor's requirements. | I reviewed and revised the generated documentation, compared reported numerical values with experimental outputs, checked repository updates, and tested the application. I retained disclosures concerning class imbalance, annotation disagreement, synthetic data, retrospective evaluation, model confidence, generalization limitations, and outstanding data redistribution permissions. |

## Additional Disclosure

Generative AI was used throughout Phase 3 as an assistant for project planning, software development, debugging, experimental analysis, and technical documentation. It was also used directly in the zero-shot baseline experiment and in the preparation of additional synthetic and AI-assisted training examples.

The reported quantitative results were obtained through executed training, evaluation, and benchmarking scripts. Reproduced competition results are explicitly identified as reproductions rather than original participant submission files.

The original test set remained unchanged throughout the augmentation experiments. However, because test performance was examined during model development and selection, the final reported test results are retrospective and should not be interpreted as an independent estimate of generalization performance.

AI-generated and AI-assisted training examples are documented separately from the original dataset. Outstanding human verification, source provenance, and redistribution limitations are explicitly acknowledged.

The final deployed SarcasmLens application uses a locally trained Hybrid Logistic Regression model. It does not require an external large language model, a paid generative AI API, or a GPU during inference.

## Responsibility

I take responsibility for the submitted project, including its implementation, experimental evaluation, model selection, documentation, and interpretation of results.

Generative AI outputs were used as assistance and were subject to execution, testing, review, and correction where applicable. Outstanding verification requirements and limitations are documented to support transparency, reproducibility, and responsible interpretation of the project results.