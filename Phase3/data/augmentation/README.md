# Training Data Augmentation

## Overview

Phase 3 investigates training data augmentation to address
the severe class imbalance in the original Turkish-English
sarcasm dataset.

All experiments retain the original 160-sample historical
test set without augmentation.

## Dataset Versions

| Version | Non-sarcastic | Ambiguous | Sarcastic | Total | Additional |
|---|---:|---:|---:|---:|---:|
| V1 | 528 | 106 | 6 | 640 | 0 |
| V2 | 528 | 106 | 200 | 834 | 194 |
| V3 | 528 | 200 | 200 | 928 | 288 |
| V4 | 528 | 200 | 248 | 976 | 336 |
| V5 | 528 | 106 | 96 | 730 | 90 |

## V1 - Original Training Dataset

The original 640 training samples are available in
`../train.csv` in the authorized research data package.

No additional Phase 3 augmentation is applied.
The original dataset includes collected conversations
and Phase 1 synthetically adapted replies.

## V2 - Synthetic Sarcastic Augmentation

V2 adds 194 AI-generated sarcastic examples to V1.

Files:

- [Training dataset](processed/train_v2.csv)
- [Synthetic sarcastic examples](synthetic/synthetic_sarcastic_194_revised.csv)
- [Provenance](processed/augmentation_provenance.csv)

## V3 - Synthetic Minority-Class Augmentation

V3 adds 194 AI-generated sarcastic examples and
94 AI-generated ambiguous examples to V1.

Files:

- [Training dataset](processed/train_v3.csv)
- [Synthetic sarcastic examples](synthetic/synthetic_sarcastic_194_revised.csv)
- [Synthetic ambiguous examples](synthetic/synthetic_ambiguous_94_revised.csv)
- [Provenance](processed/augmentation_provenance.csv)

## V4 - Source-Based SARC Adaptation

V4 extends V3 with 48 AI-assisted bilingual adaptations
derived from the Self-Annotated Reddit Corpus (SARC).

Source:
https://www.kaggle.com/datasets/danofer/sarcasm

These examples are adapted conversations, not naturally
occurring Turkish-English replies collected verbatim.

Files:

- [Training dataset](v4/processed/train_v4.csv)
- [Accepted adaptations](v4/processed/accepted_v4_adaptations.csv)
- [Provenance](v4/processed/v4_adaptation_provenance.csv)

## V5 - Additional Source-Based Augmentation

V5 extends V1 with 90 additional proposed sarcastic examples:

- 30 user-provided bilingual replies.
- 60 AI-assisted bilingual adaptations.

The original source URLs and independent human verification
are unavailable. These examples must not be treated as
independently verified authentic social-media conversations.

Files:

- [Training dataset](v5/processed/train_v5.csv)
- [Additional examples](v5/processed/additional_sarcastic_90.csv)
- [Provenance](v5/provenance/augmentation_provenance.csv)

## Validation and Experimental Protocol

The augmentation workflow includes structural validation,
duplicate screening, provenance tracking and overlap checks.

Augmentation samples are restricted to training partitions
during cross-validation. Validation partitions contain
original training examples.

The historical test set remains unchanged.

AI-generated and adapted examples have not undergone the
same five-annotator validation process as the original dataset.
Their labels are proposed experimental labels.

## Final Model Selection

The selected SarcasmLens V2 deployment model uses the
original 640 training samples without additional Phase 3
augmentation.

The model version V2 should not be confused with the
augmentation dataset version V2.

Augmentation did not consistently improve validation
performance, particularly for the sarcastic minority class.

## Licensing and Responsible Use

Original third-party content remains subject to its
applicable source terms and rights.

Synthetic and adapted examples are identified through
their provenance records. Redistribution does not imply
independent verification or ownership of underlying
third-party content.

## Related Documentation

- [Dataset Card](../../docs/DATASET_CARD.md)
- [Model Card](../../docs/MODEL_CARD.md)
- [AI Statement](../../docs/AI_STATEMENT.md)
- [Credits](../../docs/CREDITS.md)
- [Reproducibility](../../docs/REPRODUCIBILITY.md)
- [Phase 3 README](../../README.md)
