# IndicSent-M Project Documentation

**Project:** IndicSent-M — Multimodal Sentiment Analysis for Indian Languages Using Text and Images  
**Institution:** Bennett University, Greater Noida, India  
**Student:** Shriyansh Mishra  
**Supervisor:** Dr. Shubham Choudhary  
**Documentation updated:** 25 November 2026

## 1. Project summary

IndicSent-M is a research pipeline for three-class sentiment classification of
memes using image and text features. The intended study combines Hinglish
Memotion 3.0 data with Bengali MemoSen data. It includes data validation,
feature extraction, unimodal and multimodal model training, validation-only
calibration, explainability plots, and measured-metric exports.

The completed combined Track A contains 6,959 valid Memotion 3 training pairs
(Hinglish) and 4,363 MemoSen pairs (Bengali), for 11,322 examples after
validation and exact-image deduplication. The user supplied authorized
Memotion archive access; the password is not stored in code or documentation.
All four feature sets, model checkpoints, test predictions, XAI figures,
metrics workbook, IEEE LaTeX draft, and presentation have been regenerated
from the combined data. The random 70/15/15 split of available labeled
training data is not the official Memotion shared-task test evaluation.

The pipeline records observed results; it does not create labels to meet a
target score, tune on the test set, or claim that a target accuracy is
guaranteed.

## 2. Repository map

| Path | Purpose |
|---|---|
| [`src/acquire_datasets.py`](../src/acquire_datasets.py) | Clone public dataset repositories, download publicly linked archives, validate and safely extract ZIP files; prompts securely for an owner-authorized annotation archive. |
| [`src/prepare_data.py`](../src/prepare_data.py) | Discover annotation tables and images, normalize text, validate pairs, deduplicate images, and write stratified splits. |
| [`src/common.py`](../src/common.py) | Shared labels, text normalization, random seeds, CUDA autocast, and VRAM limits. |
| [`src/extract_features.py`](../src/extract_features.py) | Extract and cache text/image backbone embeddings. |
| [`src/models.py`](../src/models.py) | Residual MLP baselines, CrossSE, GMU, and smoothed focal loss. |
| [`src/train_models.py`](../src/train_models.py) | Train models, calculate test metrics, run validation-only Optuna calibration, and write checkpoints and result files. |
| [`src/xai_explain.py`](../src/xai_explain.py) | Generate comparison, confusion-matrix, and qualifying-case explainability plots. |
| [`src/generate_deliverables.py`](../src/generate_deliverables.py) | Generate a LaTeX draft and PowerPoint only when Track A includes both dataset sources. |
| [`src/verify_environment.py`](../src/verify_environment.py) | Check package availability, CUDA, GPU details, and FP16 execution. |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | Focused tests for normalization, splitting, model behavior, metrics export, and deliverable gating. |
| [`requirements.txt`](../requirements.txt) | Python package requirements. |

Generated data, embeddings, checkpoints, and experimental results are stored
outside `src/`. This public repository includes the trained checkpoints and
measured result exports. Raw and processed dataset contents and cached feature
tensors are excluded: dataset redistribution is governed by the original
sources' terms, and the feature cache includes a file above GitHub's standard
100 MB per-file limit.

| Directory | Contents |
|---|---|
| `raw_datasets/` | Acquired raw repositories and archives; do not redistribute without checking dataset terms. |
| `data/processed/` | Validated manifests, split CSVs, and `data_report.json`. |
| `cache/` | Per-track embedding tensors. |
| `checkpoints/` | PyTorch models, LightGBM model, and PCA transform. |
| `results/` | Metrics JSON, Excel workbook, predictions, and figures. |
| `paper/`, `slides/` | Generated research-paper draft and slide deck; regenerate from the latest metrics and figures. |

## 3. Environment

The verified run used system **Python 3.14.8**, **PyTorch 2.14.1+cu130**, and
an **NVIDIA GeForce RTX 3050 6GB Laptop GPU**. CUDA and FP16 autocast were
available. The existing project `.venv` has CPU-only PyTorch and was not used
for the CUDA run.

Check the environment from the repository root in PowerShell:

```powershell
python src\verify_environment.py --require-cuda
```

The script reports the active Python executable, PyTorch/CUDA versions,
detected GPU and VRAM, required package availability, and an FP16 CUDA smoke
test.
`requirements.txt` lists the Python dependencies. For a new environment,
install a PyTorch build compatible with the selected Python and CUDA runtime
before installing the remaining requirements; installing the default PyTorch
package may not provide CUDA support.

The pipeline applies deterministic seeds (42, 102, and 2026 where applicable),
CUDA FP16 autocast, and a 2.5 GiB total-GPU-use guard. Actual available VRAM
also depends on other processes running on the machine. The prior
MemoSen-only feature extraction reported 0.92 GiB peak PyTorch-reserved VRAM;
the combined-data extraction is being rerun and will produce a new measurement.

## 4. Data acquisition and preparation

### Acquisition

Run:

```powershell
python src\acquire_datasets.py
```

The acquisition script clones the public Memotion 3.0 and MemoSen repositories
if absent, downloads MemoSen and publicly linked Memotion image archives, and
checks ZIP signatures and archive members before extraction. To process an
owner-authorized encrypted annotation archive, pass its local path; the
password is requested with a hidden prompt and is not saved:

```powershell
python src\acquire_datasets.py --memotion-annotation-archive path\to\annotations.zip
```

To skip the Memotion image archives:

```powershell
python src\acquire_datasets.py --skip-memotion-images
```

Dataset use and redistribution must follow the owners' terms. The available
Memotion annotation CSV contains labeled training rows only. Its five-level
overall sentiment is mapped to three classes (`very_positive` to `positive`,
`very_negative` to `negative`); the raw label is retained for audit. Humour,
sarcasm, offensiveness, and motivation fields are retained as auxiliary
annotations and are not used as sentiment targets.

### Discovery and validation

Preparation searches `raw_datasets/`, `DATASET/`, the project directory, its
parent, and the user's `Downloads` directory, with a bounded scan depth. It
supports CSV, TSV, JSON, JSONL, XLSX, and XLS annotation tables. Recognized
columns must provide meme text, an image reference, and a three-class
sentiment label.

Text preprocessing applies Unicode NFKC normalization, converts emoji to
descriptive text, removes URLs and @handles, collapses whitespace, and
preserves Indic scripts and sentence punctuation. Labels are accepted only
when they map explicitly to negative, neutral, or positive. Missing/corrupt
images and invalid rows are skipped with logging. Exact duplicate images are
identified by SHA-256 and deduplicated.

Run preparation:

```powershell
python src\prepare_data.py --seed 42
```

Track A is the supplied three-class sentiment label. A stratified 70/15/15
split is written to `data/processed/track_a.csv` and separate
`track_a_train.csv`, `track_a_validation.csv`, and `track_a_test.csv` files.
`data_report.json` records actual counts, class/source counts, invalid and
duplicate rows, and Track B status.

Latest preparation (`--seed 42`) found 11,372 annotation rows and 11,327
valid image-text pairs before deduplication. It excluded 45 invalid rows and
five duplicate images, retaining 11,322 pairs: 6,959 from Memotion 3 and
4,363 from MemoSen. The resulting split is 7,925 train, 1,698 validation,
and 1,699 test. Three-class counts are 4,464 negative, 3,245 neutral, and
3,613 positive. Memotion's raw counts are 2,954 neutral, 1,896 positive,
1,437 negative, 372 very_positive, and 300 very_negative. These numbers
describe the available labeled data and should be refreshed from
`data/processed/data_report.json` if preparation changes.

Track B is **not** constructed by changing labels based on model scores or
auxiliary cues. It is produced only when the annotation table contains a
separate, independently annotated label for every included row:

```powershell
python src\prepare_data.py --track-b-label-column independent_sentiment
```

The alternate label column must differ from the Track A label column.

## 5. Feature extraction

The extractor creates four 768-dimensional feature arrays per track:

| Key | Backbone | Representation |
|---|---|---|
| `muril` | `google/muril-base-cased` | Average of CLS and attention-mask mean pooling. |
| `labse` | `sentence-transformers/LaBSE` | Attention-mask mean pooling. |
| `siglip` | `google/siglip-base-patch16-224` | Image embedding from SigLIP. |
| `vit` | `google/vit-base-patch16-224` | Pretrained CLS token; the checkpoint's newly initialized pooler is not used. |

Run the four-backbone extraction on CUDA:

```powershell
python src\extract_features.py --tracks track_a --batch-size 4 --device cuda
```

The small batch size limits VRAM usage. Each backbone is loaded and processed
separately. Images are validated again during extraction, tensors are checked
for the expected shape, and NaN/Inf values are replaced with zero. The
combined-data cache contains four finite `(11322, 768)` tensors and is saved to
`cache/track_a_features.pt`. The observed peak reserved VRAM for this extraction
was 0.92 GiB.

To recompute one backbone in an existing cache, use `--backbones`:

```powershell
python src\extract_features.py --tracks track_a --backbones vit --batch-size 4 --device cuda
```

A partial update is accepted only when cached sample IDs match the current
prepared manifest.

## 6. Models and training

### Models

1. **Text-only:** concatenated MuRIL and LaBSE embeddings (1,536 dimensions)
   through a LayerNorm, residual MLP, dropout, and classifier.
2. **Image-only:** concatenated SigLIP and ViT embeddings (1,536 dimensions)
   through the same baseline structure.
3. **IndicSent-CrossSE:** each modality is projected to 512 dimensions, passed
   through bidirectional multi-head cross-modal attention, and combined as
   `F = [T, V, |T - V|, T * V]`. A squeeze-and-excitation channel gate and
   learned modality gate precede classification.
4. **GMU:** a gated text/image fusion model used as an ensemble component.
5. **LightGBM interaction model:** PCA-reduced concatenated, absolute
   difference, and elementwise-product features.
6. **IndicSent-Ensemble:** averages probabilities from the three-seed
   CrossSE ensemble, GMU, and LightGBM. Per-class probability multipliers are
   optimized using validation predictions only.

The CrossSE model uses pooled vector representations as one token per
modality. Accordingly, its multi-head attention operates over pooled
representations rather than word- or patch-level token sequences.

### Training and calibration

Training uses batch size 32, AdamW (learning rate `3e-4`, weight decay `1e-2`),
cosine learning-rate scheduling, class-weighted label-smoothed focal loss
(gamma 2.0, smoothing 0.05), and early stopping on validation macro-F1
(maximum 50 epochs, patience 7). CrossSE is trained with seeds 42, 102, and
2026. Text-only, image-only, and GMU use seed 42 in the current implementation.
Optuna class-multiplier calibration defaults to 200 trials.

Run the measured Track A pilot:

```powershell
python src\train_models.py --tracks track_a --optuna-trials 200 --device cuda
```

The held-out test partition is used only for final evaluation. It is not used
for early stopping, model selection, or multiplier optimization. The run writes
PyTorch and joblib checkpoints under `checkpoints/`, predictions under
`results/`, `results/metrics_summary.json`, and
`results/benchmark_comparison.xlsx`.

## 7. Latest combined Track A experiment

The completed combined experiment uses only available labeled data: Memotion 3
training annotations and MemoSen annotations. It is a stratified random split,
not the official Memotion challenge test evaluation and not a source-held-out
cross-dataset transfer experiment. Source samples occur in every split.

| Source | Language | Total | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| Memotion 3 | Hinglish | 6,959 | 4,844 | 1,051 | 1,064 |
| MemoSen | Bengali | 4,363 | 3,081 | 647 | 635 |
| **Combined** | — | **11,322** | **7,925** | **1,698** | **1,699** |

Combined class supports are 4,464 negative, 3,245 neutral, and 3,613 positive.
For Memotion, the five-level `overall` labels were mapped using
`very_negative` → negative and `very_positive` → positive. Track B was not
produced because no complete independent aligned sentiment labels were
supplied. All Optuna search was confined to validation predictions.

### Overall held-out test metrics

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text-only | 0.4685 | 0.4778 | 0.4770 | 0.4653 | 0.4669 | 0.5026 | 0.5037 | 0.3896 |
| Image-only | 0.4968 | 0.4977 | 0.4930 | 0.4926 | 0.5010 | 0.5749 | 0.4265 | 0.4765 |
| IndicSent-CrossSE | **0.5486** | **0.5769** | **0.5563** | **0.5490** | **0.5541** | 0.6063 | **0.5252** | 0.5155 |
| GMU | 0.5191 | 0.5122 | 0.5105 | 0.5105 | 0.5207 | 0.6109 | 0.4308 | 0.4900 |
| IndicSent-Ensemble | 0.5409 | 0.5312 | 0.5280 | 0.5243 | 0.5346 | **0.6439** | 0.4834 | 0.4454 |

CrossSE has the best aggregate accuracy, macro precision/recall, macro-F1,
weighted-F1, and neutral/positive F1 among the displayed systems; GMU has the
best negative F1. The probability ensemble does **not** improve over CrossSE
on this split: its macro-F1 is lower by 2.48 percentage points, accuracy by
0.77 points, and weighted-F1 by 1.95 points. Thus the ensemble is retained as
an evaluated candidate, not claimed as the best model.

### Results by dataset source

These are slices of the same held-out test partition, not independent
cross-dataset test protocols. They reveal substantial source/domain variation:

| Source | Model | Test n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| Memotion 3 | Text-only | 1,064 | 0.4098 | 0.3463 | 0.3746 |
| Memotion 3 | Image-only | 1,064 | 0.4013 | 0.3896 | 0.3988 |
| Memotion 3 | CrossSE | 1,064 | 0.4342 | 0.3666 | 0.3952 |
| Memotion 3 | GMU | 1,064 | 0.4117 | 0.4042 | 0.4117 |
| Memotion 3 | Ensemble | 1,064 | 0.4276 | **0.4098** | 0.4204 |
| MemoSen | Text-only | 635 | 0.5669 | 0.3813 | 0.5666 |
| MemoSen | Image-only | 635 | 0.6567 | 0.5082 | 0.6655 |
| MemoSen | CrossSE | 635 | **0.7402** | **0.5326** | **0.7357** |
| MemoSen | GMU | 635 | 0.6992 | 0.5163 | 0.6994 |
| MemoSen | Ensemble | 635 | 0.7307 | 0.5079 | 0.7084 |

The aggregate score should not be read as uniform performance across both
datasets. In particular, MemoSen is substantially easier for these models
than Memotion 3 under this mixed-source random split. Report per-source results
with any aggregate score.

### Pairwise comparisons and confusion counts

Absolute score differences (percentage points) on this single held-out split:

| Comparison | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| CrossSE − text-only | +8.00 | +8.37 | +8.72 |
| CrossSE − image-only | +5.18 | +5.64 | +5.31 |
| GMU − text-only | +5.06 | +4.52 | +5.38 |
| GMU − image-only | +2.24 | +1.79 | +1.97 |
| Ensemble − text-only | +7.24 | +5.90 | +6.77 |
| Ensemble − image-only | +4.41 | +3.16 | +3.36 |
| Ensemble − CrossSE | −0.77 | −2.48 | −1.95 |

These are descriptive differences, not statistical significance tests or
confidence intervals. Test supports in label order negative, neutral,
positive are 670, 487, and 542. The following matrices use rows=true and
columns=predicted in the same class order:

| Model | Negative row | Neutral row | Positive row |
|---|---|---|---|
| Text-only | (288, 206, 176) | (64, 306, 117) | (124, 216, 202) |
| Image-only | (351, 162, 157) | (91, 219, 177) | (109, 159, 274) |
| CrossSE | (335, 204, 131) | (48, 323, 116) | (52, 216, 274) |
| GMU | (394, 127, 149) | (105, 207, 175) | (121, 140, 281) |
| Ensemble | (463, 123, 84) | (139, 248, 100) | (166, 168, 208) |

CrossSE correctly classified 323/487 neutral examples (neutral recall 0.663);
the ensemble classified 248/487 (recall 0.509). This is an improvement over
the historical MemoSen-only pilot's neutral score, but does not establish that
neutral ambiguity or collapse is solved. Do not compare the combined result
directly with the cited public SOTA numbers without matching dataset versions,
splits, label mappings, and scoring protocols.

### Calibration, seeds, and modality-gate diagnostic

Optuna ran 200 trials on validation data. The objective was the mean of
validation accuracy and macro-F1; best objective was 0.5638. Multipliers in
negative/neutral/positive order were `[1.6813, 1.3989, 1.2565]`. Test labels
were not used to select these values.

The seed-specific CrossSE modality gate is strongly one-sided, but the
favoured modality is **not stable across seeds**. Mean test weights
(text, image) were:

| Seed | Mean text weight | Mean image weight |
|---|---:|---:|
| 42 | 0.999782 | 0.000223 |
| 102 | 0.002705 | 0.997294 |
| 2026 | 0.002930 | 0.997073 |

The updated XAI figure plots the mean gate weights across all three seeds for
each case, avoiding a saturated single-seed bar. The numerical seed-level
means are reported above because the three seeds show two image-favoring gates
and one text-favoring gate, a serious seed-instability and interpretability
limitation.
Cross-modal attention in this implementation consumes one pooled vector per
modality, not word- and patch-token sequences. The attention map is not
fine-grained text-region grounding, and the gate plot is not evidence that
modalities are balanced.

### XAI qualification and benchmark caveat

Four test examples met all pre-specified XAI conditions: Memotion 3 source,
annotated sarcasm label other than `not_sarcastic`, text-only incorrect, and
seed-averaged CrossSE correct. The displayed source labels were `general`
once and `twisted_meaning` three times. The figure contains pretrained ViT
attention rollout, MuRIL Gradient × Input token attribution, and seed-42
CrossSE modality weights. Attention rollout is not classifier-specific
Grad-CAM; neither visualization establishes causal explanations.

No Memotion official test labels were present in this run, and no published
benchmark was reproduced. The random split and three-to-two label aggregation
are protocol differences that preclude claiming direct SOTA comparability.

## 8. Historical MemoSen-only experiment and measured results

This is the earlier MemoSen-only pilot, retained for historical context. Its
numbers are not the current `results/metrics_summary.json` results and should
not be confused with the combined-data experiment:

- **Source:** MemoSen only.
- **Language:** Bengali.
- **Valid pairs after filtering/deduplication:** 4,363.
- **Train / validation / test:** 3,054 / 654 / 655.
- **Calibration:** validation only.
- **Test used for model selection:** false.

Held-out test metrics:

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text-only | 0.5634 | 0.4521 | 0.4511 | 0.4380 | 0.5884 | 0.6846 | 0.1375 | 0.4919 |
| Image-only | 0.6244 | 0.5224 | 0.5416 | 0.5121 | 0.6570 | 0.7160 | 0.1786 | 0.6416 |
| IndicSent-CrossSE | 0.7130 | 0.5851 | 0.5686 | **0.5739** | 0.7105 | 0.7891 | 0.2895 | 0.6430 |
| GMU | 0.6733 | 0.5483 | 0.5886 | 0.5564 | 0.6867 | 0.7469 | 0.2655 | 0.6567 |
| IndicSent-Ensemble | **0.7298** | **0.6052** | 0.5531 | 0.5672 | **0.7198** | **0.8052** | 0.2462 | **0.6501** |

The ensemble has the highest accuracy and weighted-F1; CrossSE has the highest
macro-F1. Neutral-class performance remains a limitation: ensemble neutral F1
is 0.2462. The test-set class supports are 409 negative, 44 neutral, and 202
positive. The confusion counts below use rows=true and columns=predicted in
the order negative, neutral, positive:

| Model | True negative → (negative, neutral, positive) | True neutral → (negative, neutral, positive) | True positive → (negative, neutral, positive) |
|---|---:|---:|---:|
| Text-only | (267, 76, 66) | (22, 11, 11) | (82, 29, 91) |
| Image-only | (266, 78, 65) | (25, 15, 4) | (43, 31, 128) |
| IndicSent-CrossSE | (320, 13, 76) | (24, 11, 9) | (58, 8, 136) |
| IndicSent-Ensemble | (339, 9, 61) | (27, 8, 9) | (67, 4, 131) |

The ensemble correctly identifies 8 of 44 neutral examples (18.2% recall) and
predicts neutral only 21 times. The GMU's aggregate and per-class F1 scores are in the historical metrics
table. The old MemoSen-only prediction artifact did not retain GMU probabilities,
so that historical run has no GMU confusion matrix in its original artifact.

### Pairwise comparisons

The following are absolute percentage-point differences on this one test
partition; they are descriptive, not statistical significance tests:

| Comparison | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| CrossSE − text-only | +14.96 pp | +13.59 pp | +12.21 pp |
| CrossSE − image-only | +8.85 pp | +6.18 pp | +5.36 pp |
| GMU − text-only | +10.99 pp | +11.84 pp | +9.83 pp |
| GMU − image-only | +4.89 pp | +4.43 pp | +2.98 pp |
| Ensemble − text-only | +16.64 pp | +12.92 pp | +13.14 pp |
| Ensemble − image-only | +10.53 pp | +5.51 pp | +6.29 pp |
| Ensemble − CrossSE | +1.68 pp | −0.67 pp | +0.93 pp |

The ensemble improves accuracy and weighted-F1 over CrossSE but has lower
macro-F1. There is no reproduced Memotion or MemoSen published baseline in
this run. Published scores must not be presented as a direct comparison until
the paper, dataset version, label mapping, split, and metric definition have
been verified and shown to match.

### Calibration details

Optuna ran 200 validation-only trials. Its objective is the mean of validation
accuracy and validation macro-F1. The best observed objective was 0.6640; the
class multipliers were approximately `[1.8419, 1.8144, 1.7884]` for
negative/neutral/positive. The multipliers are similar in magnitude and did
not eliminate the neutral-class error pattern. Test metrics were computed
after calibration and were not used to select the multipliers.

### Modality-gate diagnostic

A direct diagnostic of the seed-42 CrossSE checkpoint over the held-out test
set found mean gate weights of about 0.9985 for text and 0.0015 for image.
The image weight was nonzero for some examples, but the learned gate is
strongly text-favoring. The multimodal attention path can inject image context
into the projected text representation before this gate, so this statistic
alone does not prove that the model never uses image information. It does mean
the gate plot is one-sided and cannot be used to claim balanced modality
contribution. The gate distribution and image-ablation results should be
addressed explicitly in a paper.

All metrics above describe the prior single MemoSen-only run. They are not directly
comparable to published results unless the dataset version, split, labels, and
scoring protocol match. The metrics do not establish statistical significance
or generalization to Hinglish or other datasets.

## 9. Explainability and plots

Generate figures after training:

```powershell
python src\xai_explain.py --track track_a --device cuda
```

The figures are written to `results/figures/`:

- `fig1_model_comparison.png`: accuracy, macro-F1, and weighted-F1.
- `fig2_confusion_matrices.png`: normalized text-only and ensemble confusion
  matrices.
- `fig3_xai_case_studies.png`: up to four test examples where text-only is
  incorrect and CrossSE is correct; shows pretrained ViT attention rollout,
  MuRIL Gradient × Input token attribution, and CrossSE gate weights averaged
  across three seeds; per-seed average gate values are reported in the
  documentation because the learned gate varies greatly across seeds.

The prior MemoSen-only predictions contain 154 examples meeting the
text-wrong/CrossSE-correct criterion; the historical figure displays the first
four in test-manifest order. These cases are not verified sarcastic examples.
The combined-data XAI selection now additionally requires a Memotion 3
annotation other than `not_sarcastic`; MemoSen has no matching independent
sarcasm labels. ViT attention rollout is a pretrained-model attention
visualization, not classifier-specific Grad-CAM.

## 10. Deliverables

The latest combined-data artifacts are:

- `results/metrics_summary.json` (overall and source-sliced held-out test results)
- `results/benchmark_comparison.xlsx` (Test metrics, Protocol, and Source test metrics sheets)
- `results/figures/fig1_model_comparison.png`
- `results/figures/fig2_confusion_matrices.png`
- `results/figures/fig3_xai_case_studies.png`
- `checkpoints/` (Text-only, image-only, three CrossSE seeds, GMU, LightGBM,
  and PCA)
- `paper/IndicSent_M_IEEE.tex` (IEEE-format draft, populated from measured metrics)
- `slides/IndicSent_M_Presentation.pptx` (10-slide presentation)

Regenerate the paper and slide deck after changing the metrics or figures:

```powershell
python src\generate_deliverables.py
```

The generator refuses to create Pan-Indic deliverables unless Track A contains
both source datasets. The LaTeX source was generated, but no LaTeX compiler is
installed in the checked environment, so a compiled PDF was not verified.
Before submission, verify references, official venue formatting, dataset
permissions, and whether the random mixed-source protocol answers the intended
research question.

## 11. Tests and verification

Run focused tests and syntax checks from the repository root:

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -v
```

The current test suite contains eleven focused tests. It checks normalization,
label handling, stratified split proportions, valid-pair discovery,
multimodal model shapes/gates, focal-loss gradients, workbook export, and
refusal to create Pan-Indic deliverables from single-source metrics. It does
not replace a complete rerun of data acquisition, model training, or GPU
verification.

For the detailed run history, model comparisons, confusion counts, and
step-by-step research-paper requirements, see
[`RESEARCH_PAPER_READINESS.md`](RESEARCH_PAPER_READINESS.md).
