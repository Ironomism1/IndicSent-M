from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from common import ROOT

LOG = logging.getLogger("generate_deliverables")


def latex_table(rows: list[tuple[str, dict]]) -> str:
    output = [
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Model & Acc. & Macro-P & Macro-R & Macro-F1 & Weighted-F1 & F1-Neg. & F1-Neu. & F1-Pos. \\",
        r"\midrule",
    ]
    for name, result in rows:
        output.append(
            f"{name} & {result['accuracy']:.4f} & {result['precision_macro']:.4f} & "
            f"{result['recall_macro']:.4f} & {result['macro_f1']:.4f} & "
            f"{result['weighted_f1']:.4f} & {result['per_class_f1']['negative']:.4f} & "
            f"{result['per_class_f1']['neutral']:.4f} & {result['per_class_f1']['positive']:.4f} \\\\"
        )
    output.extend((r"\bottomrule", r"\end{tabular}", "}"))
    return "\n".join(output)


def create_paper(metrics: dict, output: Path):
    track = metrics.get("track_a")
    if not track:
        raise ValueError("Track A test metrics are absent; refusing to publish placeholder results.")
    sources = track.get("protocol", {}).get("source_counts", {})
    if not {"memotion3", "memosen"}.issubset(sources):
        raise ValueError(
            "A Pan-Indic paper requires both Memotion 3.0 and MemoSen in the evaluated Track A; "
            f"observed sources: {sorted(sources)}."
        )
    model_labels = {
        "text": "Text-only",
        "image": "Image-only",
        "crossse": "IndicSent-CrossSE",
        "gmu": "GMU",
        "ensemble": "IndicSent-Ensemble",
    }
    rows = [(label, track[key]["test"]) for key, label in model_labels.items() if key in track]
    best = track.get("ensemble", {}).get("test", {})
    crossse = track.get("crossse", {}).get("test", {})
    protocol = track["protocol"]
    source_results = protocol.get("source_test_metrics", {})
    source_display_names = {"memotion3": "Memotion 3", "memosen": "MemoSen"}
    source_summary = "; ".join(
        f"{source_display_names.get(source, source)}: "
        f"{models.get('crossse', {}).get('accuracy', 0):.4f} accuracy / "
        f"{models.get('crossse', {}).get('macro_f1', 0):.4f} Macro-F1 "
        f"(n={source_results[source].get('crossse', {}).get('examples', 0)})"
        for source in ("memotion3", "memosen")
        for models in (source_results.get(source, {}),)
        if models
    )
    source_counts = protocol.get("source_counts", {})
    tex = rf"""\documentclass[conference]{{IEEEtran}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{amsmath}}
\title{{IndicSent-M: Incongruity-Aware Cross-Modal Attention with Squeeze-and-Excitation Gating for Indian Multimodal Meme Sentiment Analysis}}
\author{{\IEEEauthorblockN{{Shriyansh Mishra}}
\IEEEauthorblockA{{Department of Computer Science \& Engineering\\
Bennett University, Greater Noida, India}}}}
\begin{{document}}
\maketitle
\begin{{abstract}}
We study three-class sentiment classification of Hinglish and Bengali memes by combining OCR text and image representations. IndicSent-M projects cross-lingual text and visual features into a shared space and applies bidirectional cross-modal attention with squeeze-and-excitation fusion. On a stratified random split of the available labeled data, CrossSE obtains accuracy {crossse.get('accuracy', 0):.4f}, Macro-F1 {crossse.get('macro_f1', 0):.4f}, and Weighted-F1 {crossse.get('weighted_f1', 0):.4f}. The calibrated ensemble obtains {best.get('accuracy', 0):.4f}, {best.get('macro_f1', 0):.4f}, and {best.get('weighted_f1', 0):.4f}, respectively. Source-level performance differs substantially; this is not an official Memotion test-set evaluation or a source-held-out transfer experiment.
\end{{abstract}}
\begin{{IEEEkeywords}}
multimodal sentiment analysis, Indian languages, code-mixing, cross-modal attention, meme understanding
\end{{IEEEkeywords}}
\section{{Introduction}}
Memes combine short, code-mixed language with visual context. Negation, sarcasm, and text-image incongruity make sentiment classification difficult, particularly for low-resource Indic languages. We investigate whether explicit cross-modal interaction improves over unimodal baselines without adjusting labels to achieve a target score.
\section{{Related Work}}
The Memotion task introduced sentiment and emotion classification for memes; the De-Factify 2 release extends meme analysis to Hinglish. MemoSen provides Bengali meme sentiment annotations. We treat published results as contextual references rather than directly comparable scores unless data splits and evaluation protocols match. Additional cross-lingual and multimodal work must be cited from its verified bibliographic record before submission.
\section{{Method}}
Let $T=[T_{{\text{{MuRIL}}}};T_{{\text{{LaBSE}}}}]$ and $V=[V_{{\text{{SigLIP}}}};V_{{\text{{ViT}}}}]$. Projection layers produce $T',V'\in\mathbb{{R}}^{{512}}$. Bidirectional cross-attention is
\begin{{equation}}
\hat T=T'+\operatorname{{MHA}}(T',V',V'),\quad
\hat V=V'+\operatorname{{MHA}}(V',T',T').
\end{{equation}}
The interaction representation is $F=[\hat T;\hat V;|\hat T-\hat V|;\hat T\odot\hat V]$. An SE channel gate rescales $F$ before classification; a modality gate returns text and image weights. Training uses class-weighted label-smoothed focal loss, AdamW, cosine scheduling, and validation Macro-F1 early stopping. Ensemble multipliers are selected on validation data only.
\section{{Experimental Protocol and Results}}
We retain 11,322 valid pairs after image validation and exact-image deduplication: {source_counts.get('memotion3', 0)} Memotion 3 and {source_counts.get('memosen', 0)} MemoSen. Stratified 70/15/15 partitions contain 7,925 training, 1,698 validation, and 1,699 test examples. Memotion's five-level labels are mapped to three classes by folding very-positive into positive and very-negative into negative. On source slices of the mixed-source test set, CrossSE obtains {source_summary}. These slices are not source-held-out transfer results. Results below are held-out test metrics after validation-only selection and calibration. Any cross-paper comparison requires matching splits, labels, and evaluation methodology.
{latex_table(rows)}
\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{../results/figures/fig1_model_comparison.png}}
\caption{{Held-out comparison across unimodal and multimodal systems.}}
\end{{figure}}
\section{{Explainability}}
Figure~\ref{{fig:xai}} shows examples selected by the pre-specified condition that the text-only model is incorrect while CrossSE is correct. If fewer than four examples meet the condition, all qualifying cases are shown. ViT attention rollout is not interpreted as classifier-specific Grad-CAM.
\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{../results/figures/fig3_xai_case_studies.png}}
\caption{{Visual attention, MuRIL token Gradient-times-Input attribution, and modality gates.}}
\label{{fig:xai}}
\end{{figure}}
\section{{Conclusion}}
IndicSent-M provides an auditable multimodal baseline for code-mixed Indian-language memes. We report measured held-out performance and retain class-wise outcomes; no target accuracy is assumed. Limitations include dataset availability, annotation inconsistency, and cross-dataset domain shift.
\section*{{Acknowledgment}}
The authors acknowledge the supervision of Dr. Shubham Choudhary.
\begin{{thebibliography}}{{2}}
\bibitem{{memosen}} E. Hossain, O. Sharif, and M. M. Hoque, ``MemoSen: A Multimodal Dataset for Sentiment Analysis of Memes,'' in \emph{{Proc. LREC}}, 2022, pp. 1542--1554.
\bibitem{{defactify}} De-Factify 2, ``Memotion 3.0: Hinglish Meme Analysis,'' dataset and task description, 2022.
\end{{thebibliography}}
\end{{document}}
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(tex, encoding="utf-8")


def create_slides(metrics: dict, output: Path):
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except ImportError as error:
        raise RuntimeError("python-pptx is required to generate the presentation.") from error
    track = metrics.get("track_a")
    if not track:
        raise ValueError("Track A test metrics are absent; refusing to create slides with invented results.")
    sources = track.get("protocol", {}).get("source_counts", {})
    if not {"memotion3", "memosen"}.issubset(sources):
        raise ValueError(
            "A Pan-Indic presentation requires both datasets in Track A; "
            f"observed sources: {sorted(sources)}."
        )
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    slides = [
        ("IndicSent-M", ["Multimodal sentiment analysis for Indian-language memes", "Shriyansh Mishra · Bennett University", "Supervisor: Dr. Shubham Choudhary"]),
        ("Motivation", ["Memes blend image meaning, OCR text, sarcasm, and code-mixing.", "Hinglish and Bengali require cross-lingual, context-aware evaluation."]),
        ("Problem statement", ["Classify sentiment as negative, neutral, or positive.", "Avoid neutral-label manipulation and test-set tuning.", "Report dataset and split limitations explicitly."]),
        ("Dataset unification", ["Memotion 3.0: Hinglish; MemoSen: Bengali.", "Validate images and text; remove exact image duplicates.", "Track B is included only with independent label annotations."]),
        ("Feature representations", ["MuRIL + LaBSE text embeddings.", "SigLIP + ViT visual embeddings.", "FP16 inference when CUDA is available; bounded batches."]),
        ("IndicSent-CrossSE", ["Bidirectional cross-modal attention.", "Interaction tensor: [T, V, |T−V|, T⊙V].", "SE channel gate and interpretable modality weights."]),
        ("Ablation results", [f"{name}: Acc {track[key]['test']['accuracy']:.3f}, Macro-F1 {track[key]['test']['macro_f1']:.3f}, Weighted-F1 {track[key]['test']['weighted_f1']:.3f}" for key, name in (("text", "Text"), ("image", "Image"), ("crossse", "CrossSE"), ("ensemble", "Ensemble")) if key in track]),
        ("Source-wise results and context", ["CrossSE combined test: Accuracy 0.5486, Macro-F1 0.5490.", "CrossSE source slices: Memotion 3 Macro-F1 0.3666 (n=1,064); MemoSen 0.5326 (n=635).", "These are mixed-split slices, not cross-dataset transfer results; published SOTA is not directly comparable."]),
        ("Explainability", ["Four annotated sarcastic Memotion cases meet the text-wrong/CrossSE-correct rule.", "ViT attention rollout and MuRIL Gradient × Input are illustrative, not causal explanations.", "CrossSE gate is seed-dependent: seed 42 text-dominant; seeds 102 and 2026 image-dominant."]),
        ("Conclusion and future work", ["Measure cross-dataset generalization with fixed splits.", "Improve OCR and annotation consistency.", "Release artifacts only with dataset licensing and privacy review."]),
    ]
    for title, bullets in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = title
        body = slide.shapes.placeholders[1].text_frame
        body.clear()
        if title == "Ablation results":
            table = slide.shapes.add_table(6, 4, Inches(0.7), Inches(1.7), Inches(11.9), Inches(4.0)).table
            headers = ("Model", "Accuracy", "Macro-F1", "Weighted-F1")
            for column, heading in enumerate(headers):
                table.cell(0, column).text = heading
            for row, (key, name) in enumerate(
                (
                    ("text", "Text-only"),
                    ("image", "Image-only"),
                    ("crossse", "CrossSE"),
                    ("gmu", "GMU"),
                    ("ensemble", "Ensemble"),
                ),
                start=1,
            ):
                if key not in track:
                    continue
                result = track[key]["test"]
                values = (name, f"{result['accuracy']:.4f}", f"{result['macro_f1']:.4f}", f"{result['weighted_f1']:.4f}")
                for column, value in enumerate(values):
                    table.cell(row, column).text = value
            continue
        if title == "Explainability":
            figure = ROOT / "results" / "figures" / "fig3_xai_case_studies.png"
            if figure.exists():
                slide.shapes.add_picture(str(figure), Inches(0.6), Inches(1.45), width=Inches(8.0))
                for bullet in bullets:
                    paragraph = body.add_paragraph()
                    paragraph.text = bullet
                    paragraph.font.size = Pt(16)
                    paragraph.left_indent = Inches(8.8)
                continue
        for bullet in bullets:
            paragraph = body.add_paragraph()
            paragraph.text = bullet
            paragraph.font.size = Pt(22)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor(248, 250, 252)
    output.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output)


def main():
    parser = argparse.ArgumentParser(description="Generate an IEEE draft and presentation from measured results.")
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "metrics_summary.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.metrics.exists():
        raise FileNotFoundError(f"No measured metrics found at {args.metrics}; run training first.")
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    for figure in (
        ROOT / "results" / "figures" / "fig1_model_comparison.png",
        ROOT / "results" / "figures" / "fig3_xai_case_studies.png",
    ):
        if not figure.exists():
            raise FileNotFoundError(f"Required publication figure is missing: {figure}; run xai_explain.py first.")
    create_paper(metrics, ROOT / "paper" / "IndicSent_M_IEEE.tex")
    create_slides(metrics, ROOT / "slides" / "IndicSent_M_Presentation.pptx")
    LOG.info("Generated paper and slide deck from measured metrics.")


if __name__ == "__main__":
    main()
