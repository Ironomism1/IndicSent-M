# IndicSent-M Research-Paper Readiness Guide

This checklist records the combined-data experiment and the remaining work for
a defensible research paper. It distinguishes completed work from missing
experiments and writing tasks. The random split of available labeled training
data is not the official Memotion shared-task test evaluation.

## Status at a glance

### Completed in this workspace

- [x] Created acquisition, preparation, feature extraction, model training,
  XAI, environment-check, and deliverable-generation scripts.
- [x] Downloaded and validated the publicly available MemoSen archive and
  Memotion image archives.
- [x] Processed the user-authorized Memotion training annotations without
  saving the password; preserved raw sentiment and auxiliary emotion fields.
- [x] Prepared 11,322 combined pairs: 6,959 Memotion 3 and 4,363 MemoSen.
- [x] Created a stratified Track A split: 7,925 train, 1,698 validation,
  1,699 test.
- [x] Extracted all four combined-data feature tensors on CUDA FP16:
  `(11322, 768)` each, with 0.92 GiB peak reserved VRAM.
- [x] Trained Text-only, Image-only, three CrossSE seeds, GMU, and the
  LightGBM/PCA component; ran 200 validation-only Optuna trials.
- [x] Exported combined test predictions, metrics JSON, and workbook with
  source-specific test metrics.
- [x] Generated the three 300-DPI figures, IEEE LaTeX source, and 10-slide
  PowerPoint deck from the combined-data results.
- [x] Ran 11 focused tests and Python syntax compilation successfully.
- [x] Kept the test split out of early stopping, model selection, and
  probability-multiplier optimization.

### Blocked or incomplete

- [ ] Evaluate official Memotion shared-task test annotations; only labeled
  training annotations are currently available locally.
- [ ] Produce Track B only if independently annotated labels are supplied.
  Do not derive Track B labels from model predictions, target scores, or
  unverified emotion/sarcasm heuristics.
- [ ] Address the one-sided CrossSE modality gate and neutral-class errors.
- [ ] Run equal-budget, repeated-seed baselines and needed ablations.
- [ ] Verify and reproduce any published benchmark comparisons.
- [ ] Complete the literature review, bibliography, figures, full paper,
  ethics/licensing checks, and submission-format review.
- [ ] Compile the generated LaTeX source using an IEEE template/toolchain and
  review the resulting PDF; no LaTeX compiler is installed in this runtime.

## Historical MemoSen-only run record

This sequence records the work actually completed in the current workspace:

1. **Environment:** verified system Python 3.14.8, PyTorch 2.14.1+cu130,
   CUDA 13.0, all required package names available, and FP16 execution on the
   RTX 3050 6GB Laptop GPU. The existing `.venv` remained CPU-only and was not
   used for the GPU run.
2. **Acquisition:** cloned the public dataset repositories and downloaded
   MemoSen and the public Memotion train/validation/test image archives.
   The Memotion annotations remained encrypted; no request was submitted and
   no access control was bypassed.
3. **Preparation:** read 4,372 MemoSen workbook rows, rejected four invalid
   rows, found 4,368 valid pairs before deduplication, removed five
   duplicate-image rows, and retained 4,363 examples. The prepared labels
   were 2,727 negative, 291 neutral, and 1,345 positive. Track B was omitted
   because independent labels were not supplied.
4. **Splitting:** prepared seed-42 stratified splits with 3,054 train, 654
   validation, and 655 test examples.
5. **Features:** extracted MuRIL, LaBSE, SigLIP, and ViT features with batch
   size 4 and CUDA FP16. The first ViT load warned that the pooler weights
   were newly initialized; the extractor was corrected to use the pretrained
   CLS token and the ViT cache was recomputed selectively. All final feature
   tensors have shape `(4363, 768)` and passed finite-value checks.
6. **Training:** trained text-only and image-only models, three CrossSE seeds,
   GMU, and the PCA/LightGBM ensemble. Ran 200 Optuna trials on validation
   predictions and evaluated the resulting system once on the held-out test
   partition.
7. **Exports:** wrote model checkpoints, `results/metrics_summary.json`,
   `results/benchmark_comparison.xlsx`, and held-out predictions. A direct
   checkpoint diagnostic found the text-favoring CrossSE gate described
   above.
8. **XAI:** the first attempt returned no ViT attention maps under the default
   SDPA backend. The XAI ViT instance was switched to eager attention. The
   final run generated comparison and confusion plots plus four example
   visualizations; 154 examples met the selection rule, and the figure shows
   the first four. Bengali token labels use Nirmala UI. Attention rollout is
   not classifier-specific Grad-CAM.
9. **Quality checks:** Python compilation and all ten focused unit tests
   passed after adding authorized annotation ingestion and auxiliary-label
   preservation. The historical deliverable generation remained gated
   because its Track A contained only MemoSen.

## Latest combined-data preparation

The user supplied the authorized Memotion Shared Task archive credentials.
The encrypted training annotation CSV was validated and extracted locally;
no password was recorded in code or documentation. Preparation produced:

| Item | Observed value |
|---|---:|
| Annotation rows | 11,372 |
| Valid image-text pairs before deduplication | 11,327 |
| Invalid rows excluded | 45 |
| Duplicate image rows excluded | 5 |
| Retained Track A examples | 11,322 |
| Memotion 3 examples | 6,959 |
| MemoSen examples | 4,363 |
| Train / validation / test | 7,925 / 1,698 / 1,699 |
| Negative / neutral / positive | 4,464 / 3,245 / 3,613 |

Memotion's five-value `overall` annotation is mapped to three classes by
folding `very_positive` into `positive` and `very_negative` into `negative`.
The original raw label and available humour, sarcasm, offensive, and
motivational labels are retained as audit metadata; the auxiliary fields are
not used to derive sentiment labels. Current labels are from the available
training annotations. Thus the random combined split is not the official
Memotion competition test evaluation and should not be reported as such.
The prepared manifest includes 3,004 `twisted_meaning`, 1,942 `general`,
1,468 `not_sarcastic`, and 545 `very_twisted` Memotion sarcasm labels.
Combined feature extraction completed with all four `(11322, 768)` tensors
finite and 0.92 GiB peak reserved GPU memory. Combined model training,
validation-only calibration, XAI, source-specific metrics, and the draft
deliverables have since been regenerated.

### Combined held-out results

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Text-only | 0.4685 | 0.4653 | 0.4669 |
| Image-only | 0.4968 | 0.4926 | 0.5010 |
| CrossSE | **0.5486** | **0.5490** | **0.5541** |
| GMU | 0.5191 | 0.5105 | 0.5207 |
| Ensemble | 0.5409 | 0.5243 | 0.5346 |

CrossSE is the top overall model on these three metrics. The ensemble trails
CrossSE by 0.77 accuracy, 2.48 Macro-F1, and 1.95 Weighted-F1 percentage
points. Source-level results differ substantially: CrossSE scores 0.4342
accuracy / 0.3666 Macro-F1 on Memotion 3 (n=1,064) and 0.7402 / 0.5326 on
MemoSen (n=635). These are slices of one random mixed-source test set, not
source-held-out transfer results. Detailed per-class metrics, confusion
counts, pairwise comparisons, calibration, and gate diagnostics are in
[`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md) and
`results/metrics_summary.json`.

## 1. Freeze the research question and protocol

Before any new training:

1. Write a narrow research question, for example whether combining text and
   image features improves three-class meme sentiment over the same-split
   unimodal baselines.
2. State the primary metric in advance. Macro-F1 is appropriate to foreground
   given class imbalance; also report accuracy, macro precision/recall,
   weighted-F1, and each class's F1.
3. Decide whether the paper evaluates:
   - a random stratified in-domain split;
   - a source-held-out transfer split (train on one dataset, test on another);
   - or both as separate, explicitly named protocols.
4. Do not combine source-level results in one headline score without also
   reporting per-source performance. A random split of merged data does not
   by itself establish cross-dataset generalization.
5. Freeze label mappings, dataset version, duplicate policy, split seed,
   model-selection rule, and calibration objective before examining final
   test results.
6. Preserve one untouched test partition per declared protocol. Use only
   training and validation data for architecture choices, early stopping,
   threshold calibration, and hyperparameter search.
7. Record deviations from this plan and rerun affected experiments rather than
   silently changing labels or reporting only favorable results.

## 2. Obtain and document authorized data

### Memotion 3.0

1. Submit the dataset owner's access request yourself and follow the terms
   provided by the owner.
2. Place the authorized annotation files and corresponding images under
   `raw_datasets/` or `DATASET/`.
3. Record the exact archive/source URL, release/version, access date, license
   or agreement, annotation fields, and any restrictions on figures or
   redistribution.
4. Verify that every annotation row maps to the correct image and that the
   labels correspond to the intended three-class task.
5. Do not assume that a publicly available image archive implies permission
   to redistribute labels or extracted images.

### MemoSen and data reconciliation

The current MemoSen workbook has 4,372 annotation rows. Preparation found
4,368 valid pairs before deduplication: four invalid rows were excluded and
five duplicate-image rows removed, leaving 4,363 unique valid pairs. Dataset
descriptions in the repository README and cited paper report different overall
counts (4,368 and 4,417); report the count actually loaded by this pipeline and
explain the filtering, rather than choosing a published count without
reconciliation.

### After authorization

1. Run `python src\prepare_data.py --seed 42` and inspect
   `data/processed/data_report.json`.
2. Confirm source counts, language counts, class counts, invalid rows,
   duplicate rows, and split counts. Manually audit a sample of accepted and
   rejected rows.
3. Inspect image identifiers, OCR/text fields, label meanings, missingness,
   and possible annotator disagreement. Document each dataset's annotation
   protocol and known limitations.
4. Check for exact and near-duplicate images across both sources and across
   splits; current SHA-256 deduplication removes exact image duplicates but
   does not establish that near-duplicates or meme templates are separated.
5. Check text duplication and leakage, including reused captions, OCR
   boilerplate, usernames, source markers, and collection-specific artifacts.
6. Decide whether split grouping by source, template, or near-duplicate cluster
   is necessary. Explain the trade-off between a random in-domain split and
   a stricter generalization split.
7. If proposing a Track B, verify the independent annotation source, label
   definition, completeness, agreement, and mapping before running the
   `--track-b-label-column` option. Record it as a different task/protocol,
   not a relabeled version of Track A.

## 3. Re-run the experiment reproducibly

Run from the repository root in the verified CUDA Python environment:

```powershell
python src\verify_environment.py --require-cuda
python src\acquire_datasets.py
python src\prepare_data.py --seed 42
python src\extract_features.py --tracks track_a --batch-size 4 --device cuda
python src\train_models.py --tracks track_a --optuna-trials 200 --device cuda
python src\xai_explain.py --track track_a --device cuda
```

Add Track B only if its independent label source is complete:

```powershell
python src\prepare_data.py --track-b-label-column independent_sentiment
python src\extract_features.py --tracks track_b --batch-size 4 --device cuda
python src\train_models.py --tracks track_b --optuna-trials 200 --device cuda
python src\xai_explain.py --track track_b --device cuda
```

For each run, archive or record:

- Python, PyTorch, CUDA, Transformers, LightGBM, scikit-learn, and Optuna
  versions; GPU model and VRAM.
- Source archive versions/checksums, model identifiers/revisions, data
  manifest checksum, preprocessing choices, label mappings, and split
  membership.
- Random seeds, batch size, precision, optimizer, learning-rate schedule,
  early-stopping epoch, training duration, and checkpoint selection rule.
- Optuna search-space definition, trial count, sampler seed, objective, best
  validation score, and selected class multipliers.
- Any failed runs, restarts, filtering changes, and cache regeneration.

The environment verifier checks package availability and CUDA/FP16 execution;
the ten current unit tests do not constitute a complete reproduction of
acquisition or training. Re-run them after code changes:

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -v
```

## 4. Strengthen experimental comparisons

### Current model comparison

The current held-out test comparison is:

| Model | Accuracy | Macro-F1 | Weighted-F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|---:|---:|---:|
| Text-only | 0.5634 | 0.4380 | 0.5884 | 0.6846 | 0.1375 | 0.4919 |
| Image-only | 0.6244 | 0.5121 | 0.6570 | 0.7160 | 0.1786 | 0.6416 |
| CrossSE | 0.7130 | **0.5739** | 0.7105 | 0.7891 | **0.2895** | 0.6430 |
| GMU | 0.6733 | 0.5564 | 0.6867 | 0.7469 | 0.2655 | 0.6567 |
| Ensemble | **0.7298** | 0.5672 | **0.7198** | **0.8052** | 0.2462 | **0.6501** |

On this split, the ensemble exceeds text-only by 16.64 percentage points in
accuracy, 12.92 points in Macro-F1, and 13.14 points in Weighted-F1. Against
image-only, the differences are +10.53, +5.51, and +6.29 points, respectively.
CrossSE has the best Macro-F1; the ensemble is 0.67 points lower in Macro-F1
than CrossSE while being 1.68 points higher in accuracy and 0.93 points higher
in Weighted-F1. GMU is an additional comparison/ensemble component, not one of
the four headline systems requested for the primary ablation.

These are descriptive differences from one held-out split. They are not
confidence intervals, statistical significance tests, or proof of
generalization. Do not phrase them as statistically significant improvements.

### Repeated-seed consistency

The current CrossSE system is averaged over three seeds (42, 102, 2026), but
text-only, image-only, and GMU use seed 42 only; LightGBM also uses one seed.
For a paper-quality comparison:

1. Train every learned baseline and proposed model across the same predeclared
   seed set and report mean ± standard deviation for validation and test
   metrics.
2. Keep the same data split across model comparisons. If multiple split seeds
   are used, report them separately from model-initialization seeds.
3. Preserve per-seed predictions and checkpoints. Report whether the ensemble
   averages probabilities, logits, or model-level scores.
4. Add uncertainty intervals, for example paired bootstrap confidence
   intervals over test examples. Use a preselected paired test for accuracy
   comparisons if appropriate, and disclose its assumptions.
5. Do not repeatedly inspect the test set while selecting models or deciding
   which result to publish.

### Required ablations

The current comparison does not isolate which CrossSE components cause gains.
Implement and evaluate, under the same split and training budget:

- Text-only and image-only baselines (already run).
- Simple concatenation fusion without cross-attention.
- Cross-attention without the modality gate.
- Modality gate without cross-attention.
- Remove the absolute-difference term from `[T, V, |T - V|, T * V]`.
- Remove the elementwise-product term.
- Remove or replace the SE channel gate.
- Compare focal loss/class weighting with an explicitly stated standard loss.
- Compare the calibrated ensemble against the uncalibrated probability
  average and each ensemble component.
- If adding modality dropout or gate regularization, select its strength on
  validation only and report both the unregularized and regularized results.

Do not force gate weights toward 50/50 merely to improve the plot. A regularizer
must have a methodological rationale, be tuned without test feedback, and be
reported as part of the method.

### Neutral-class and error analysis

Current test supports are 409 negative, 44 neutral, and 202 positive. The
ensemble confusion matrix (rows=true, columns=predicted; order negative,
neutral, positive) is:

```text
                 Predicted
True             Negative  Neutral  Positive
Negative             339        9        61
Neutral                27        8         9
Positive               67        4       131
```

The ensemble predicts neutral only 21 times and correctly identifies 8 of 44
neutral examples. Analyze the class imbalance, label ambiguity, error types,
and confidence distribution. Report this limitation; do not claim neutral
collapse is eliminated. If experimenting with sampling, class weights,
calibration, or alternate thresholds, choose them on validation data and
retain the original test evaluation protocol.

### CrossSE gate and attention interpretation

The seed-42 checkpoint's mean test gate is approximately 0.9985 text and
0.0015 image. The four plotted examples are similarly text-favoring. The
attention modules receive one pooled vector per modality (sequence length
one), not word tokens and image patches. This has two consequences for the
paper:

1. Describe the implemented attention as interaction between pooled modality
   representations; do not imply fine-grained token-to-region grounding.
2. Do not present the gate graph as evidence of balanced image/text weighting.
   Report gate distributions and run an image ablation (including replacing
   image inputs with zeros or permuted images) to measure whether visual
   information actually affects predictions.

If the research claim requires token/patch-level cross-attention, modify the
feature pipeline to retain appropriately aligned sequences, reimplement the
model, retrain every affected system, regenerate XAI, and update the
documentation. Do not retrofit the description without changing the model.

## 5. Verify external benchmark comparisons and references

No published benchmark result has been reproduced in the current run. Before
adding external comparison numbers:

1. Obtain the cited paper or official benchmark page and record complete
   bibliographic metadata: authors, exact title, venue, year, pages or
   article number, DOI/arXiv ID, and URL.
2. Verify dataset release/version, language, label mapping, split, train/test
   sizes, class distribution, metric averaging (macro/weighted), and whether
   the score is validation or test.
3. Compare only like-for-like results. If the published method uses a
   different dataset version, split, labels, or metric, label it as context
   and explicitly state that scores are not directly comparable.
4. Reproduce a baseline locally when code/data permit; record commit/revision,
   dependencies, and any deviations.
5. Check every requested citation (including Memotion 3.0, MemoSen,
   De-Factify, NUAA-QMUL-AIIT, NYCU-TWO, wentaorub, and CHiPSAL references)
   against its actual publication. Do not cite a guessed title or use an
   unverified acronym as a paper citation.
6. Add related work that accurately distinguishes text-only, vision-only,
   multimodal fusion, code-mixed language processing, meme sentiment,
   sarcasm/incongruity, and explainability.

The values previously supplied as target/SOTA context must not be copied into
the results table until their sources and protocols are verified. No target
accuracy or Macro-F1 is guaranteed by this project.

## 6. Explainability and qualitative analysis required

The current XAI image shows four of the 154 test examples where text-only is
incorrect and CrossSE is correct. The selection rule does not verify sarcasm;
the current MemoSen preparation contains no independent sarcasm label.

Before publication:

- Select cases with a predeclared criterion and show how many qualified
  examples existed before selecting the displayed subset.
- If describing an example as sarcastic, have the label supported by dataset
  annotation or a clearly documented human review protocol.
- Keep original image provenance and publication permissions in mind.
- Describe the current ViT map as pretrained attention rollout, not
  classifier-specific Grad-CAM.
- Describe MuRIL attribution as Gradient × Input with the exact target logit,
  tokenization, and sign convention.
- Report gate values numerically and include the observed gate-collapse
  limitation. The generated case-study panel shows three-seed mean gate
  weights rather than a saturated single-seed bar; the per-seed means are
  documented alongside the plot.
- Avoid describing attention or gradient attribution as causal explanation.
- Consider adding a quantitative faithfulness/sensitivity check and
  independent human assessment rather than relying only on illustrative
  visualizations.

Current figures are:

- `results/figures/fig1_model_comparison.png`
- `results/figures/fig2_confusion_matrices.png`
- `results/figures/fig3_xai_case_studies.png`

The first two compare Track A models and the text-only/ensemble confusion
matrices. The third uses ViT attention rollout, MuRIL token attribution, and
three-seed mean CrossSE gate values.

## 7. Paper structure and required content

Use the target conference's current IEEE template and submission rules. Do not
assume that exactly six pages are allowed; page limits, anonymous review,
reference formatting, and supplementary-material rules depend on the venue.

### Title, authors, abstract

- Keep the title aligned with the actual method and data.
- List student, department, Bennett University, location, and supervisor
  acknowledgment only in the format allowed by the chosen venue.
- State the actual number of datasets, languages, and evaluated examples.
- Report the selected primary metric and best verified held-out score.
- Mention the major limitations (single-source if applicable, neutral
  performance, and gate behavior).
- Do not claim 80–85% performance, state-of-the-art, or sarcasm detection
  unless supported by the final experiment and verified comparisons.

### Introduction and contributions

- Explain the task and why image/text mismatch and code-mixing matter.
- State the low-resource Indic-language scope accurately.
- Define the research questions and contributions as testable claims.
- Avoid claiming novelty until a complete literature search distinguishes
  existing fusion, attention, incongruity, and SE methods.

### Related work

- Cite primary sources, not only repository READMEs or secondary summaries.
- Cover the exact Memotion and MemoSen releases used.
- Include comparable multimodal meme-sentiment and code-mixed/Indic-language
  methods.
- Verify each paper's bibliographic metadata and metric before comparison.
- Distinguish similar acronyms and datasets; do not conflate benchmark tasks.

### Dataset and protocol

Report source/version, languages, authorized access/licensing, annotation
instructions, sentiment mapping, example counts before/after filtering,
class/source distribution, duplicate/corrupt-image handling, preprocessing,
split strategy, seed, and exact train/validation/test counts. State whether
examples or meme templates can cross splits and how leakage was checked.
Describe Track B separately and only if it exists with independent labels.

### Method

Describe feature model IDs/revisions and pooling, input dimensions,
normalization, batch size, precision, CrossSE equations, gate, interaction
features, loss, optimizer, schedule, class weighting, early stopping,
checkpoint-selection rule, ensemble construction, PCA, LightGBM settings,
Optuna search space/objective/trials, and validation-only calibration. Ensure
the prose, equations, and diagrams match the code that generated the results.

### Experiments and results

Include:

- A dataset/split/class distribution table.
- A complete metrics table for text-only, image-only, CrossSE, GMU, ensemble,
  and every required ablation.
- Accuracy, macro precision/recall, macro-F1, weighted-F1, and per-class F1.
- Confusion matrices and neutral-class analysis.
- Repeated-seed mean/standard deviation and uncertainty estimates, once
  computed.
- Validation calibration results separately from final test results.
- Reproduced external benchmarks only when protocols match; otherwise mark
  them explicitly as context, not direct comparisons.
- Error analysis and any dataset/source-specific results.

### Explainability, limitations, and conclusion

State how examples were selected, what the visualizations can and cannot
establish, whether sarcasm labels exist, and how the gate behaves. Discuss
domain shift, class imbalance, annotation noise, OCR/text quality, compute,
single-token pooled attention, data access, and reproducibility. Conclude only
what the experiments support; separate measured findings from proposed future
work.

## 8. Publication and artifact release checklist

- [ ] Obtain authorization and confirm dataset/model licenses permit the
  intended use and release.
- [ ] Remove private paths, credentials, personal information, and restricted
  raw assets from public artifacts.
- [ ] Include environment/dependency versions and exact commands; consider a
  tested lock file or environment export.
- [ ] Save split manifests and checksums so the evaluated examples can be
  identified without redistributing restricted images.
- [x] Save held-out predictions for all five evaluated models, including GMU,
  in `results/predictions_track_a.pt`.
- [ ] Record all-seed results, uncertainty, run duration, and failed/aborted
  runs.
- [ ] Regenerate metrics, workbook, figures, and paper tables from the same
  final run rather than hand-copying numbers.
- [ ] Verify every table against `results/metrics_summary.json`.
- [ ] Confirm figure legibility, Indic fonts, 300-DPI export, captions,
  accessible colors, and rights to show example memes.
- [ ] Compile LaTeX with the actual venue class; resolve references, figure
  paths, overfull lines, missing glyphs, and warnings.
- [ ] Check length, anonymity, formatting, supplementary-file, and
  submission requirements for the selected venue.
- [ ] Have the supervisor and an independent reviewer check methodology,
  citations, claims, limitations, and calculations.
- [ ] Archive the exact code revision, manifests, config, checkpoints, metrics,
  figures, and paper version associated with submission.

The current `src/generate_deliverables.py` is a gated draft generator, not a
completed publication package. It refuses to generate the Pan-Indic files
unless both Memotion 3.0 and MemoSen occur in Track A. Even after that gate is
satisfied, complete the checklist above and verify all references and venue
requirements before submission.
