# IndicSent-M

### Multimodal sentiment analysis for Hinglish and Bengali memes

IndicSent-M is a research pipeline for three-class meme sentiment
classification. It combines text and visual representations, compares
unimodal and multimodal models, and includes data validation, evaluation,
explainability, and research deliverables.

> **Research note:** Reported results are measured on a random split of the
> available labeled data. This is not the official Memotion shared-task test
> evaluation and does not establish cross-dataset generalization.

## Research snapshot

The current Track A run contains **11,322 validated examples**: 6,959 from
Memotion 3.0 (Hinglish) and 4,363 from MemoSen (Bengali). The stratified split
contains 7,925 training, 1,698 validation, and 1,699 test examples.
Memotion's five sentiment labels are transparently mapped to three classes;
its humour, sarcasm, offensiveness, and motivation labels are retained as
auxiliary metadata, not sentiment targets.

| Model | Test macro-F1 |
|---|---:|
| Text-only | 0.4653 |
| Image-only | 0.4926 |
| CrossSE multimodal | **0.5490** |
| GMU multimodal | 0.5105 |
| Validation-calibrated ensemble | 0.5243 |

These are observed results, not guaranteed performance targets. Calibration
uses validation data only; the held-out test set was not used for model
selection.

### Evaluation figures

| Model comparison | Confusion matrices | Explainability examples |
|---|---|---|
| ![Model comparison](results/figures/fig1_model_comparison.png) | ![Confusion matrices](results/figures/fig2_confusion_matrices.png) | ![Explainability examples](results/figures/fig3_xai_case_studies.png) |

Full metrics, evaluation protocol, and exports are in [`results/`](results/).

## Repository contents

- [`src/`](src/) — acquisition, data preparation, feature extraction, model
  training, explainability, and deliverable-generation scripts.
- [`tests/`](tests/) — focused pipeline tests.
- [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) — setup,
  methodology, and implementation details.
- [`docs/RESEARCH_PAPER_READINESS.md`](docs/RESEARCH_PAPER_READINESS.md) —
  research reporting and validation checklist.
- [`checkpoints/`](checkpoints/) — trained model and feature-transform
  checkpoints.
- [`results/`](results/) — measured metrics, predictions, comparison workbook,
  and figures.
- [`paper/`](paper/) and [`slides/`](slides/) — research paper draft and
  presentation.

Raw and processed dataset files, as well as cached feature tensors, are not
included. Dataset access and redistribution are governed by their respective
owners' terms; obtain the data from the original sources and place authorized
copies under `raw_datasets/` or `DATASET/`. The feature cache also contains a
file larger than GitHub's standard 100 MB per-file limit.

## Data sources and attribution

- **Memotion 3.0:** Hinglish meme sentiment annotations from the De-Factify 2
  workshop. See the [dataset project](https://aiisc.ai/defactify2/) and its
  distribution terms.
- **MemoSen:** Bengali meme sentiment dataset. See the [LREC 2022
  paper](https://aclanthology.org/2022.lrec-1.165/) and the
  [dataset source](https://github.com/eftekhar-hossain/MemoSen).

Dataset descriptions report different MemoSen counts (4,368 in its repository
README and 4,417 in the paper abstract). This project reports the number of
valid pairs actually loaded rather than assuming either published count.
Please cite the original dataset publications when using their data.

## Environment

The verified run used Python 3.14, CUDA-enabled PyTorch 2.14.1+cu130, and an
NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM. Check your environment with:

```powershell
python src\verify_environment.py --require-cuda
```

Install the requirements in a compatible Python environment and select a
PyTorch build appropriate for your Python and CUDA versions. See
[`requirements.txt`](requirements.txt) and the detailed
[environment notes](docs/PROJECT_DOCUMENTATION.md#3-environment).

## Reproduce the pipeline

First obtain dataset files you are authorized to use. Then run from the
repository root:

```powershell
python src\acquire_datasets.py
python src\prepare_data.py
python src\extract_features.py --tracks track_a --batch-size 4
python src\train_models.py --tracks track_a --optuna-trials 200
python src\xai_explain.py --track track_a
python src\generate_deliverables.py
```

For an owner-authorized encrypted annotation archive, provide its local path.
The password is requested through a hidden prompt and is not saved:

```powershell
python src\acquire_datasets.py --memotion-annotation-archive path\to\annotations.zip
```

Track B requires an independently annotated sentiment field; it is not
produced by rewriting Track A labels. Supply one with
`--track-b-label-column COLUMN_NAME`, or the pipeline omits Track B. Feature
extraction processes one backbone at a time and uses small batches to limit
GPU memory use.

## Research limitations

- Memotion annotations cover its labeled training data; the combined random
  split is not the official shared-task evaluation.
- The results do not demonstrate cross-dataset generalization.
- Track B is unavailable without independently aligned labels.
- No minimum accuracy or macro-F1 is guaranteed.
- The reported MemoSen count is the valid count in this run, not a resolution
  of differing counts in the source descriptions.

For implementation details, assumptions, and the complete evaluation
protocol, see the [project documentation](docs/PROJECT_DOCUMENTATION.md).
