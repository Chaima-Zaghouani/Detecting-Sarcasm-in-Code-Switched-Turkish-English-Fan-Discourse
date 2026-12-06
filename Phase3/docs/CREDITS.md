# Credits and Licensing

**Project:** Detecting Sarcasm in Code-Switched Turkish–English Fan Discourse  
**Application:** SarcasmLens  
**Course:** ARI 510, University of Michigan–Flint  
**Student:** Chaima Zaghouani

## 1. Project contributions

Chaima Zaghouani conducted the project development, experimental evaluation, model selection and application integration, with AI assistance disclosed in [AI_STATEMENT.md](AI_STATEMENT.md).

## 2. Competition participants

The following participants are acknowledged for their competition approaches, which were reproduced and evaluated as part of Phase 3.

| Participant | Approach |
|---|---|
| Jayden Farrell | Word- and character-level TF-IDF with weighted Logistic Regression; contextual and metadata features; neural network alternative. |
| Abdulhakim YM Abayu | Reply-level TF-IDF with weighted Logistic Regression and probability adjustment. |
| Belhassen Khefacha | Multilingual BERT with an MLP classifier; character-level TF-IDF with weighted Logistic Regression. |

SarcasmLens V2 builds on lexical classification approaches investigated during the competition and adds contextual and linguistic feature fusion. Reproduced submissions are identified as reproductions, not original participant prediction files. Attribution does not imply permission to redistribute participant notebooks, code or model artifacts. Obtain permission or establish an applicable license before redistribution.

## 3. Dataset and annotation credits

The original dataset contains 800 Turkish–English conversation pairs, including naturally collected social-media conversations and synthetically adapted replies associated with Reddit and YouTube. The five annotators are acknowledged for their labeling contributions. Their identities are not published here.

- [Reddit](https://www.reddit.com/)
- [YouTube](https://www.youtube.com/)
- [Dataset card](DATASET_CARD.md)

The existing project dataset license identifies project-created annotations and metadata as CC BY 4.0, subject to the rights of their contributors. This does not relicense original social-media comments or override platform terms, privacy obligations or third-party rights. Consult the repository's `Dataset/LICENSE.md` and verify source-level permissions before release. Restricted data should be shared with the instructor only through an authorized channel.

Additional sources explored during augmentation research include [CodeSwitch-Reddit](https://github.com/ellarabi/CodeSwitch-Reddit), [Turkish–English code-switching corpus](https://github.com/zeynepyirmibes/code-switching-tr-en) and [SARC](https://www.kaggle.com/datasets/danofer/sarcasm). These resources were explored during augmentation research. SARC contributed 48 AI-assisted adaptations to the experimental V4 dataset. None of these additional augmentation sources contributed samples to the selected deployment model. Source-specific licenses and redistribution conditions must be respected.

The 288 AI-generated augmentation examples are documented separately and were not used to train the selected deployment model.

V4 adds 48 AI-assisted bilingual adaptations of SARC source candidates to V3 (976 rows); source permissions and human label verification remain unresolved. V5 independently adds 90 proposed sarcastic pairs to V1 (730 rows): 30 user-provided bilingual replies and 60 AI-adapted replies, with user-reported source provenance not independently verified. These examples include everyday-domain conversations. Neither V4 nor V5 was used in the deployed model. The original test set remained unchanged. Additional counts across variants are not additive because V4 includes V3.

## 4. Pretrained model credits

| Model | Source | Role |
|---|---|---|
| Multilingual BERT | [bert-base-multilingual-cased](https://huggingface.co/bert-base-multilingual-cased) | Frozen embeddings, fine-tuning and experimental feature fusion. |
| XLM-RoBERTa | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | Frozen embeddings and fine-tuning experiments. |

| Qwen2.5-7B-Instruct | [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Local experimental LLM classifier and fusion |

Relevant publications:

- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. [ACL Anthology](https://aclanthology.org/N19-1423/).
- Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. [ACL Anthology](https://aclanthology.org/2020.acl-main.747/).

The selected SarcasmLens V2 model does not require either pretrained transformer during inference. Consult the upstream model cards and license files before redistributing experimental checkpoints.

## 5. Software acknowledgments

| Software | Project use |
|---|---|
| [Python](https://www.python.org/) | Programming language |
| [NumPy](https://numpy.org/) | Numerical computation |
| [pandas](https://pandas.pydata.org/) | Data processing |
| [SciPy](https://scipy.org/) | Scientific computation |
| [scikit-learn](https://scikit-learn.org/) | Feature extraction, classifiers and evaluation |
| [joblib](https://joblib.readthedocs.io/) | Model serialization |
| [PyTorch](https://pytorch.org/) | Transformer experiments |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Pretrained transformer experiments |
| [Streamlit](https://streamlit.io/) | Application interface |
| [Plotly](https://plotly.com/python/) | Interactive visualizations |
| [Matplotlib](https://matplotlib.org/) | Research figures |
| [threadpoolctl](https://github.com/joblib/threadpoolctl) | CPU benchmarking controls |
| [Playwright](https://playwright.dev/python/) | Hosted browser benchmark |
| [psutil](https://github.com/giampaolo/psutil) | Memory benchmarking |

Each dependency retains its upstream license. See the pinned requirements files for the software versions used. Preserve required notices when redistributing third-party software.

## 6. AI acknowledgment

OpenAI ChatGPT was used for development assistance, zero-shot baseline experiments, synthetic augmentation, qualitative analysis assistance and documentation. See [AI_STATEMENT.md](AI_STATEMENT.md) for details. The selected application performs inference without an external generative AI service.

## 7. Project licensing and release status

Original project software is offered under the [MIT License](../../LICENSE), limited to material the author has authority to license. Datasets, participant-owned code and third-party software are outside that grant. The selected model has a separate [licensing notice](../models/LICENSE.md), which grants no additional redistribution license. The original competition splits are now publicly tracked; publication does not establish third-party redistribution permission.

The application is already publicly hosted. The following permission checks remain outstanding and should be resolved before further publication:

- Confirm permissions for participant-derived code and artifacts.
- Verify the original dataset's source provenance and redistribution conditions.
- Review the selected trained model for applicable release restrictions.
- Exclude raw comments, private annotation records, test predictions and restricted artifacts from the public deployment package unless their release is authorized.
- Preserve upstream license and attribution notices.
- Confirm that previously tracked repository files and history do not expose restricted material; `.gitignore` alone does not remove them.

## 8. Related documentation

- [Dataset card](DATASET_CARD.md)
- [Model card](MODEL_CARD.md)
- [AI usage statement](AI_STATEMENT.md)
- [Project README](../README.md)

## Augmentation Dataset Attribution

The published augmentation datasets include the following
distinct categories of additional training material:

- V2: 194 AI-generated sarcastic examples.
- V3: 194 AI-generated sarcastic and 94 ambiguous examples.
- V4: V3 plus 48 AI-assisted adaptations derived from SARC.
- V5: 30 user-provided bilingual replies and 60 AI-assisted
  bilingual adaptations.

SARC source:

https://www.kaggle.com/datasets/danofer/sarcasm

ChatGPT assisted with synthetic example generation,
bilingual adaptation, structural screening and documentation.

The additional examples are not presented as independently
verified, naturally occurring social-media conversations.

Source attribution and provenance records are provided in
the [augmentation directory](../data/augmentation/README.md).

Original third-party content and derived adaptations remain
subject to applicable source licenses, platform terms and
content-owner rights. Publication does not transfer
ownership of underlying third-party material.
