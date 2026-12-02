from __future__ import annotations

import argparse
import gc
import logging
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

os.environ.setdefault("USE_TF", "0")

from transformers import AutoModel, AutoTokenizer, ViTModel

from common import (
    LABELS,
    ROOT,
    amp_context,
    check_vram_budget,
    configure_vram_budget,
    runtime_device,
    seed_everything,
)
from models import CrossSE

LOG = logging.getLogger("xai_explain")


def load_predictions(track: str):
    return torch.load(ROOT / "results" / f"predictions_{track}.pt", map_location="cpu", weights_only=False)


def comparison_figure(metrics: dict, track: str, output: Path):
    rows = metrics.get(track, {})
    models = ("text", "image", "crossse", "ensemble")
    names = ("Text-only", "Image-only", "IndicSent-CrossSE", "IndicSent-Ensemble")
    metric_names = ("accuracy", "macro_f1", "weighted_f1")
    values = [[rows.get(model, {}).get("test", {}).get(metric, 0.0) for metric in metric_names] for model in models]
    fig, axis = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    width = 0.24
    for offset, (metric, label) in enumerate(zip(metric_names, ("Accuracy", "Macro-F1", "Weighted-F1"))):
        axis.bar(x + (offset - 1) * width, [row[offset] for row in values], width, label=label)
    axis.set_xticks(x, names, rotation=12, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test score")
    axis.set_title(f"Held-out {track.replace('_', ' ').title()} performance")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def confusion_figure(prediction: dict, output: Path):
    labels = prediction["labels"]
    model_predictions = prediction["probabilities"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key, title in zip(axes, ("text", "ensemble"), ("Text-only", "IndicSent-Ensemble")):
        matrix = confusion_matrix(labels, model_predictions[key].argmax(axis=1), labels=np.arange(3), normalize="true")
        sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=LABELS, yticklabels=LABELS, ax=axis)
        axis.set_title(title)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def attention_rollout(image_path: str, model, processor, device):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    pixels = inputs["pixel_values"].to(device)
    with torch.no_grad(), amp_context(device):
        attentions = model(pixel_values=pixels, output_attentions=True).attentions
    if device.type == "cuda":
        check_vram_budget()
    joint = torch.eye(attentions[0].shape[-1], device=device, dtype=torch.float32)
    for attention in attentions:
        matrix = attention.float().mean(dim=1)[0]
        matrix = matrix + torch.eye(matrix.shape[-1], device=device, dtype=matrix.dtype)
        matrix = matrix / matrix.sum(dim=-1, keepdim=True)
        joint = matrix @ joint
    mask = joint[0, 1:].reshape(model.config.image_size // model.config.patch_size, -1)
    mask = torch.nn.functional.interpolate(
        mask[None, None], size=(image.height, image.width), mode="bilinear", align_corners=False
    )[0, 0].cpu().numpy()
    return image, mask


def token_attribution(
    text: str,
    labse: torch.Tensor,
    image_features: torch.Tensor,
    checkpoint: Path,
    device,
):
    tokenizer = AutoTokenizer.from_pretrained("google/muril-base-cased")
    load_kwargs = {"torch_dtype": torch.float16} if device.type == "cuda" else {}
    encoder = AutoModel.from_pretrained("google/muril-base-cased", **load_kwargs).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    encoded = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    embedded = encoder.get_input_embeddings()(encoded["input_ids"]).detach().requires_grad_(True)
    hidden = encoder(inputs_embeds=embedded, attention_mask=encoded["attention_mask"]).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden[:, 0] + (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)) / 2
    text_features = torch.cat((pooled.float(), labse.to(device).reshape(1, -1).float()), dim=1)
    image_features = image_features.to(device).reshape(1, -1).float()
    model = CrossSE().to(device).eval()
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint_data["state_dict"])
    with amp_context(device):
        logits, gate = model(text_features, image_features)
    target = logits.argmax(dim=1)
    attribution = torch.autograd.grad(logits[0, target], embedded)[0]
    if device.type == "cuda":
        check_vram_budget()
    scores = (attribution * embedded).sum(dim=-1)[0].float().detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].cpu())
    keep = [
        (token, score)
        for token, score, token_id in zip(tokens, scores, encoded["input_ids"][0].cpu().tolist())
        if token_id not in tokenizer.all_special_ids and token.strip()
    ]
    gate_by_seed = [gate[0].detach().cpu().numpy()]
    for seed in (102, 2026):
        seed_model = CrossSE().to(device).eval()
        seed_checkpoint = ROOT / "checkpoints" / f"{checkpoint.stem.rsplit('_seed', 1)[0]}_seed{seed}.pt"
        seed_data = torch.load(seed_checkpoint, map_location="cpu", weights_only=False)
        seed_model.load_state_dict(seed_data["state_dict"])
        with torch.no_grad(), amp_context(device):
            _, seed_gate = seed_model(text_features.detach(), image_features)
        gate_by_seed.append(seed_gate[0].detach().cpu().numpy())
        del seed_model
    del model, encoder, tokenizer
    gc.collect()
    return keep, np.stack(gate_by_seed)


def case_study_figure(track: str, cache: dict, prediction: dict, output: Path, device):
    test_ids = prediction["sample_ids"]
    id_to_index = {sample_id: index for index, sample_id in enumerate(cache["sample_ids"])}
    original_rows = [id_to_index[sample_id] for sample_id in test_ids]
    labels = prediction["labels"]
    text_pred = prediction["probabilities"]["text"].argmax(axis=1)
    cross_pred = prediction["probabilities"]["crossse"].argmax(axis=1)
    sarcasm_labels = cache.get("auxiliary_annotations", {}).get("sarcastic", [])
    selected = [
        index for index in range(len(test_ids))
        if text_pred[index] != labels[index]
        and cross_pred[index] == labels[index]
        and cache["sources"][original_rows[index]] == "memotion3"
        and len(sarcasm_labels) > original_rows[index]
        and str(sarcasm_labels[original_rows[index]]).casefold() not in ("none", "", "not_sarcastic")
    ][:4]
    if not selected:
        fig, axis = plt.subplots(figsize=(8, 2))
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "No annotated sarcastic Memotion test cases met the text-wrong / CrossSE-correct criterion.",
            ha="center",
        )
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return 0

    fig, axes = plt.subplots(len(selected), 3, figsize=(13, 4 * len(selected)), squeeze=False)
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    load_kwargs = {"torch_dtype": torch.float16} if device.type == "cuda" else {}
    vision_model = ViTModel.from_pretrained("google/vit-base-patch16-224", **load_kwargs).to(device).eval()
    vision_model.set_attn_implementation("eager")
    checkpoint = ROOT / "checkpoints" / f"{track}_crossse_seed42.pt"
    for row_number, case_index in enumerate(selected):
        data_index = original_rows[case_index]
        image_path = cache["images"][data_index]
        image, heatmap = attention_rollout(image_path, vision_model, processor, device)
        axis = axes[row_number, 0]
        axis.imshow(image)
        axis.imshow(heatmap, cmap="jet", alpha=0.4)
        axis.set_title("Pretrained ViT attention rollout")
        axis.axis("off")

        text, gates = token_attribution(
            cache["texts"][data_index],
            cache["features"]["labse"][data_index],
            torch.cat((cache["features"]["siglip"][data_index], cache["features"]["vit"][data_index])),
            checkpoint,
            device,
        )
        text = sorted(text, key=lambda pair: abs(pair[1]), reverse=True)[:12]
        words, scores = zip(*text) if text else (["(no tokens)"], [0.0])
        axis = axes[row_number, 1]
        axis.barh(list(words)[::-1], list(scores)[::-1], color=["#2a9d8f" if value >= 0 else "#e76f51" for value in list(scores)[::-1]])
        for tick in axis.get_yticklabels():
            tick.set_fontfamily("Nirmala UI")
        axis.set_title("MuRIL Gradient × Input token attribution")
        axis.set_xlabel("Signed attribution")

        mean_gate = gates.mean(axis=0)
        axes[row_number, 2].barh(
            ("Text", "Image"),
            mean_gate,
            color=("#457b9d", "#e9c46a"),
        )
        axes[row_number, 2].set_xlim(0, 1)
        axes[row_number, 2].set_xlabel("Mean modality weight (0–1)")
        sarcasm_label = sarcasm_labels[data_index]
        axes[row_number, 2].set_title(
            f"3-seed mean gate (high seed variability) | true={LABELS[labels[case_index]]}\n"
            f"source sarcasm={sarcasm_label}"
        )
    del vision_model, processor
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description="Create held-out comparison, confusion, and XAI figures.")
    parser.add_argument("--track", choices=("track_a", "track_b"), default="track_a")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result_dir = ROOT / "results"
    metrics_path = result_dir / "metrics_summary.json"
    prediction_path = result_dir / f"predictions_{args.track}.pt"
    cache_path = ROOT / "cache" / f"{args.track}_features.pt"
    for required in (metrics_path, prediction_path, cache_path):
        if not required.exists():
            raise FileNotFoundError(f"Required experiment output does not exist: {required}")
    device = runtime_device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda":
        configure_vram_budget(device)
    seed_everything(42)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    prediction = load_predictions(args.track)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    result_dir.joinpath("figures").mkdir(parents=True, exist_ok=True)
    comparison_figure(metrics, args.track, result_dir / "figures" / "fig1_model_comparison.png")
    confusion_figure(prediction, result_dir / "figures" / "fig2_confusion_matrices.png")
    count = case_study_figure(
        args.track, cache, prediction, result_dir / "figures" / "fig3_xai_case_studies.png", device
    )
    LOG.info("Wrote figures. Cases satisfying text-wrong/CrossSE-correct condition: %d", count)


if __name__ == "__main__":
    main()
