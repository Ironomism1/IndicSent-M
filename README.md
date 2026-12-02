# IndicSent-M

[Detailed project documentation](docs/PROJECT_DOCUMENTATION.md)

Research pipeline for three-class sentiment analysis of Hinglish and Bengali
memes. The code reports measured outcomes; it does not create labels to meet a
target score or tune on the held-out test partition.

## Current data status

The public code repositories and dataset archives are under `raw_datasets/`.
The user supplied the authorized Memotion 3 Shared Task password; it is not
stored in the repository. The encrypted archive was validated and its labeled
training CSV was extracted locally. Preparation currently retains 6,959
Memotion 3 pairs and 4,363 MemoSen pairs (11,322 total) after excluding 45
invalid rows and five duplicate images. The combined Track A split contains
7,925 train, 1,698 validation, and 1,699 test rows. Memotion's five sentiment
labels are mapped transparently (`very_positive` to `positive` and
`very_negative` to `negative`), and its humour, sarcasm, offensiveness, and
motivation annotations are retained as auxiliary metadata rather than used as
sentiment targets. Track B is unavailable because independent aligned labels
were not supplied.

The available Memotion annotations cover the labeled training set only. The
combined random split is not the official Memotion shared-task test evaluation
and does not establish cross-dataset generalization.

The two dataset descriptions also state different MemoSen counts (4,368 in the
repository README and 4,417 in the cited paper abstract). The run must report
the number of valid pairs actually loaded rather than assume either count.

## Environment

The selected runtime is the existing system Python with CUDA 13.0. All listed
packages have been installed in its user site. The project `.venv` remains
untouched and CPU-only; CUDA 12.1/12.4 wheels were not compatible with its
Python 3.14 environment, so the working CUDA 13.0 build was retained.

```powershell
python src\verify_environment.py --require-cuda
```

In this workspace, the global Python is Python 3.14 with CUDA-enabled PyTorch
2.14.1+cu130 and sees an RTX 3050 Laptop GPU with 6 GB VRAM. Vision and audio
extensions are installed from the matching CUDA 13.0 index.

## Data preparation and run

Place the authorized Memotion annotations and corresponding images under
`raw_datasets/` or `DATASET/`. MemoSen's workbook is ingested directly. Tables
need recognizable text, image, and three-class sentiment columns. The
preparation step normalizes OCR text, validates images, removes exact image
duplicates, and creates stratified 70/15/15 partitions.

```powershell
python src\acquire_datasets.py
python src\prepare_data.py
python src\extract_features.py --tracks track_a --batch-size 4
python src\train_models.py --tracks track_a --optuna-trials 200
python src\xai_explain.py --track track_a
python src\generate_deliverables.py
```

For an owner-authorized encrypted annotation archive, pass its local path; the
password is requested with a hidden prompt and is not saved:

```powershell
python src\acquire_datasets.py --memotion-annotation-archive path\to\annotations.zip
```

Track B is not an automatic polarity rewrite. Supply an existing independently
annotated sentiment field with `--track-b-label-column COLUMN_NAME`; otherwise
the code omits Track B. All calibration is confined to validation data. No
minimum accuracy is guaranteed. The feature extractor processes one backbone
at a time and defaults to small batches to limit per-process VRAM use. ViT
features use the pretrained CLS token rather than the checkpoint's newly
initialized pooler. To selectively refresh one backbone in an existing cache,
pass its key with `--backbones` (for example,
`python src\extract_features.py --tracks track_a --backbones vit`); cache row
IDs are checked before a partial update is accepted.

Experiment outputs, generated papers, and model checkpoints are created only
after valid data and successful training are available. The project does not
commit raw datasets, cached embeddings, trained checkpoints, or fabricated
metrics. The deliverable generator refuses to label MemoSen-only results as a
combined Pan-Indic study.
