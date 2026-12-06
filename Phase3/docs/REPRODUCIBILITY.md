# SarcasmLens — Reproducibility Guide

**ARI 510 | University of Michigan–Flint | Chaima Zaghouani**

## Scope and prerequisites

This guide records the staged research workflow. It is not a verified one-command clean-room reproduction. Run commands from `Phase3/` in the authorized research repository. Raw data, individual annotations, participant notebooks, private predictions, manual LLM responses and model artifacts may require instructor-approved access. Do not publish restricted inputs. See [Dataset Card](DATASET_CARD.md) and [Credits](CREDITS.md).

## Environments

Use Python 3.12.10 (the recorded Windows environment). `requirements.txt` is for CPU deployment; `requirements-research.txt` and `requirements-gpu.txt` are environment snapshots, not guaranteed portable lockfiles. Create separate environments for deployment, CPU research and GPU research. For CPU research:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-research.txt
python -m pip check
```

Review platform-specific dependencies if installation fails. GPU experiments used an RTX 4000 Ada (20 GB), PyTorch 2.11.0+cu128 and Transformers 5.26.0, with BF16. Use the existing compatible `.venv_gpu` or reconstruct it from the GPU snapshot and matching CUDA wheel source. Verify CUDA availability before training. No GPU is needed for the final V2 app.

## 1. Data and competition

Required inputs: `data/train.csv` (640), `data/test.csv` (160), `data/solution.csv`, `data/sample_submission.csv`, five original annotation CSVs in `data/annotations/`, and authorized participant notebooks/approaches. Test labels are evaluation-only in individual training scripts; later model development and selection were informed by previously observed test results.

```powershell
python src/data_audit.py
python competition/reproduce_jayden.py
python competition/reproduce_abdulhakim.py
python competition/reproduce_belhassen.py
python competition/evaluate_submissions.py
python src/annotation_analysis.py
```

Expected: six reproduced participant runs; best full-test macro-F1 0.444767; 22 common mistakes (at least four of six models); Fleiss' kappa 0.12768. Reproductions match available leaderboard checks but are not recovered original predictions. Preserve original competition splits and settings.

## 2. Baselines and qualitative analysis

```powershell
python baselines/reproduce_baselines.py
python baselines/llm/prepare_llm_batches.py
```

The original Phase 2a baseline files must be present in `baselines/original/`. The new LLM experiment uses 16 batches of ten, a consistent zero-shot prompt, and manual ChatGPT web responses. Preserve the existing response files for exact scoring; do not overwrite them. For a new run, record model version, date, prompt and outputs, and do not expose test labels. LLM outputs may differ across runs.

```powershell
python baselines/llm/evaluate_llm.py
python src/benchmark_candidates.py
python src/select_model.py
python src/qualitative_error_analysis.py
```

Expected original ML full-test macro-F1 0.394887; new ChatGPT baseline 0.364237. AI-assisted qualitative review of 43 samples remains pending human verification.

## 3. Augmentation and CPU model experiments

Use the archived revised synthetic CSVs and provenance records. Do not regenerate them if exact reproduction is intended. Synthetic data are AI-generated, not collected human posts. Human label verification remains pending.

```powershell
python data/augmentation/validate_augmentation.py
python data/augmentation/validate_ambiguous.py
python data/augmentation/build_augmented_datasets.py
python src/train_augmented_models.py
python src/train_context_models.py
python src/train_transformer_models.py
python src/train_augmentation_ratios.py
python src/train_hybrid_models.py
python src/train_final_models.py
python src/prepare_deployment_model.py
python src/audit_deployment_model.py
```

The frozen transformer stage requires pretrained model downloads or cached weights. Training variants contain 640, 834 and 928 samples. New experiments use three grouped validation folds by normalized parent comment, with synthetic samples restricted to training folds. Preserve the saved folds and seed settings. V2 deployment uses only original training data, despite the similar dataset-version naming.

## 4. Fine-tuning and fusion experiments

Switch to the compatible GPU environment. Preserve pretrained revisions, seeds, fold assignments and checkpoints. The fixed-epoch fusion experiment uses five epochs without outer-validation checkpoint selection.

```powershell
python src/train_finetuned_transformers.py
python src/train_transformer_fusion.py
python src/validate_fusion_fixed_epochs.py
python src/train_final_fusion_model.py
```

Expected fixed-epoch mBERT fusion mean grouped CV macro-F1: 0.470240. The final V3 model uses all 640 original training samples. GPU and library differences can affect exact reproducibility.

## 5. Final evaluation and deployment selection

Use an environment containing both models' dependencies, including PyTorch, Transformers and psutil for the V3 CPU benchmark. Both final model artifacts and metadata must exist.

```powershell
python src/benchmark_final_fusion.py
python src/evaluate_final_fusion.py
python src/finalize_model_selection.py
```

| Metric | V2 hybrid LR | V3 mBERT fusion |
|---|---:|---:|
| Mean grouped CV macro-F1 | 0.453577 | 0.470240 |
| Full-test macro-F1 | 0.522742 | 0.492070 |
| Full-test accuracy | 0.8125 | 0.7750 |
| Mean local CPU latency (ms) | 3.635 | 149.125 |
| Artifact size (MiB) | 2.344 | 683.635 |

Benchmark protocol: one CPU thread, 100 original training inputs, ten warmups, three repeats (300 timed predictions per model), separate processes; V3 CPU FP32. RSS sampled every 10 ms. Timing varies by hardware and software. Macro-F1 includes all three labels. V2 is the retrospective deployment choice, not the CV winner among the final pair. An independent evaluation is needed; the original test set contains only two sarcastic samples.

## 6. Verify outputs and launch

Check `results/competition/`, `results/annotations/`, `results/baselines/`, `results/llm/`, `results/fusion_fixed_epochs/`, `results/final_fusion_benchmark/`, `results/final_fusion_evaluation/` and `results/final_selection/`. Verify the V2 artifact checksum against `results/final_selection/selection_decision.json`, and retain the metadata. Expected deployment audit: 160/160 prediction parity and six of six input checks passed. Run the lightweight app using [User Guide](USER_GUIDE.md). Hosted performance was measured; external user testing remains pending.

### Launch the selected deployment model

From `Phase3/`, using Windows PowerShell and Python 3.12:

```powershell
py -3.12 -m venv .venv_deploy
.\.venv_deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv_deploy\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Once Streamlit has started successfully, open `http://localhost:8501`
in your browser. Keep the terminal running while using the application.
The localhost address is only accessible on the computer running Streamlit.
If the local server is stopped, the address will not work.

No model retraining, GPU or paid API is required for inference
when the authorized V2 model artifact and metadata are available.

For access without local installation, use the
[public SarcasmLens application](https://sarcasmlens.streamlit.app/).

See the [User Guide](USER_GUIDE.md) for additional platform-specific
instructions and troubleshooting.

## Reproduction limitations

Commands reflect the recorded project workflow; not every script and prerequisite was independently inspected for this guide, and a complete clean-room run has not been performed. Inspect script configurations and missing-file errors before execution. Back up existing results and artifacts before rerunning training or batch preparation. Exact manual LLM outputs, source provenance, redistribution permissions and human verification must be preserved or resolved separately. See [AI Statement](AI_STATEMENT.md) for AI assistance and synthetic data disclosure.

## 7. Additional experiments and hosted benchmark

Use archived authorized V4/V5 inputs, original grouped folds and earlier checkpoints; the commands below record stages, not a verified clean-room pipeline. V4 source preparation requires the authorized SARC source and archived adaptation queue. V5 requires the archived 90-pair dataset and provenance. Back up results before rerunning.

```powershell
python src/prepare_v4_source_candidates.py
python src/build_v4_dataset.py
python src/train_hybrid_v4.py
python src/train_finetuned_v4.py
python src/train_transformer_fusion_v4.py
python src/train_hybrid_v5.py
python src/train_finetuned_v5.py
python src/train_transformer_fusion_v5.py
python src/train_ensemble.py
python src/optimize_deployment.py
python src/evaluate_local_llm.py
python src/evaluate_llm_fusion.py
python src/evaluate_final_deployment.py
```

Use compatible GPU dependencies for transformer and Qwen stages. Qwen requires substantial model storage (approximately 15 GB downloaded) and the archived configuration; resolved revision is unrecorded. Inspect script arguments before execution.

For hosted benchmarking, use the deployment environment with Playwright installed separately:

```powershell
python -m pip install playwright==1.65.3
python -m playwright install chromium
python -u src/benchmark_hosted_app.py
```

Hosted benchmark (December 6, 2026): Chromium automation, three excluded warmups, five repetitions for each of four selected examples (20 timed requests). Server inference mean 13.87 ms, median 12.44 ms, p95 19.08 ms; browser click-to-metric-read mean 285.51 ms, median 253.01 ms, p95 362.42 ms. Browser timing includes automation, network and UI update, not full rendering or cold start. All 20 predictions matched the expected deployed outputs; this is a consistency check, not independent accuracy. See `results/hosted_benchmark/` (relative to Phase3).

The processed augmentation datasets V2-V5 and their provenance records are included in the public repository. Other restricted research inputs and private evaluation outputs require authorized access for full reproduction.

## Original competition splits

The original competition files are now tracked in the public repository:

- [train.csv](../data/train.csv) — 640 labeled training examples.
- [test.csv](../data/test.csv) — 160 historical test inputs.
- [solution.csv](../data/solution.csv) — 160 ground-truth labels and competition split information.

Public availability does not establish source-level redistribution rights. The existing dataset license applies only to eligible project-created annotations and metadata; unresolved third-party rights remain subject to review.

## Published Augmentation Data Access

The final processed augmentation datasets are available
directly in the GitHub repository under `data/augmentation/`.

After cloning the repository, the following training files
are available without regenerating the additional examples:

- `data/augmentation/processed/train_v2.csv`
- `data/augmentation/processed/train_v3.csv`
- `data/augmentation/v4/processed/train_v4.csv`
- `data/augmentation/v5/processed/train_v5.csv`

The corresponding synthetic examples, accepted adaptations
and provenance records are also included.

See the [Augmentation Dataset README](../data/augmentation/README.md)
for the complete file structure, class distributions,
source descriptions and validation limitations.

The final processed files preserve the training data used
in the reported augmentation experiments.

The original training and historical test files and solution labels are now publicly tracked. Individual annotations are available in the repository under `Dataset/labeled_data/` (relative to the repository root); scripts expecting `data/annotations/` may require local copies. Other restricted research inputs must be obtained through the authorized research data package where they are not publicly available. See the [software license](../../LICENSE) and [model licensing notice](../models/LICENSE.md) for their distinct scopes.

Publishing the processed augmentation datasets improves
reproducibility but does not constitute an independent
clean-room reproduction of all experiments.

The deployed application does not require these augmentation
datasets at runtime.
