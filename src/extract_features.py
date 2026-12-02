from __future__ import annotations

import argparse
import gc
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

os.environ.setdefault("USE_TF", "0")

from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, SiglipModel, ViTModel

from common import (
    ROOT,
    amp_context,
    check_vram_budget,
    configure_vram_budget,
    runtime_device,
    seed_everything,
)
from prepare_data import AUXILIARY_ANNOTATION_COLUMNS

LOG = logging.getLogger("extract_features")
MODEL_IDS = {
    "muril": "google/muril-base-cased",
    "labse": "sentence-transformers/LaBSE",
    "siglip": "google/siglip-base-patch16-224",
    "vit": "google/vit-base-patch16-224",
}
BACKBONES = ("muril", "labse", "siglip", "vit")


def model_loading_kwargs(device: torch.device) -> dict:
    return {"torch_dtype": torch.float16} if device.type == "cuda" else {}


def load_with_retry(loader, model_id: str, attempts: int = 3):
    last_error = None
    for attempt in range(attempts):
        try:
            return loader(model_id)
        except (OSError, RuntimeError) as error:
            last_error = error
            if attempt + 1 == attempts:
                break
            delay = 2**attempt
            LOG.warning("Loading %s failed (%s); retrying in %ss", model_id, error, delay)
            time.sleep(delay)
    raise RuntimeError(f"Unable to load model {model_id} after {attempts} attempts") from last_error


def batched(values: list, batch_size: int):
    for start in range(0, len(values), batch_size):
        yield start, values[start : start + batch_size]


def text_embeddings(texts: list[str], model_key: str, batch_size: int, device: torch.device) -> torch.Tensor:
    model_id = MODEL_IDS[model_key]
    tokenizer = load_with_retry(lambda name: AutoTokenizer.from_pretrained(name), model_id)
    kwargs = model_loading_kwargs(device)
    model = load_with_retry(lambda name: AutoModel.from_pretrained(name, **kwargs), model_id).to(device).eval()
    result = []
    batches = batched(texts, batch_size)
    for _, batch in tqdm(batches, total=(len(texts) + batch_size - 1) // batch_size, desc=model_key):
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad(), amp_context(device):
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            pooled = (hidden[:, 0] + mean) / 2 if model_key == "muril" else mean
        result.append(pooled.float().cpu())
        if device.type == "cuda":
            check_vram_budget()
    del model, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(result, dim=0)


def image_embeddings(paths: list[str], model_key: str, batch_size: int, device: torch.device) -> torch.Tensor:
    model_id = MODEL_IDS[model_key]
    processor = load_with_retry(lambda name: AutoImageProcessor.from_pretrained(name), model_id)
    kwargs = model_loading_kwargs(device)
    if model_key == "siglip":
        model = load_with_retry(lambda name: SiglipModel.from_pretrained(name, **kwargs), model_id).to(device).eval()
    else:
        model = load_with_retry(lambda name: ViTModel.from_pretrained(name, **kwargs), model_id).to(device).eval()
    result = []
    batches = batched(paths, batch_size)
    for start, batch_paths in tqdm(
        batches, total=(len(paths) + batch_size - 1) // batch_size, desc=model_key
    ):
        images = []
        valid_positions = []
        for offset, path in enumerate(batch_paths):
            try:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
                valid_positions.append(offset)
            except (OSError, UnidentifiedImageError, ValueError) as error:
                LOG.warning("Skipping image that became unavailable during extraction: %s (%s)", path, error)
        batch_result = torch.zeros((len(batch_paths), 768), dtype=torch.float32)
        if images:
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad(), amp_context(device):
                if model_key == "siglip":
                    embedding = model.get_image_features(pixel_values=pixels)
                    if hasattr(embedding, "pooler_output"):
                        embedding = embedding.pooler_output
                else:
                    output = model(pixel_values=pixels)
                    embedding = output.last_hidden_state[:, 0]
            if embedding.shape[-1] != 768:
                raise ValueError(f"{model_key} expected a 768-dimensional image embedding, got {embedding.shape[-1]}")
            batch_result[valid_positions] = embedding.float().cpu()
            del pixels
        result.append(batch_result)
        if device.type == "cuda":
            check_vram_budget()
        del images
    del model, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(result, dim=0)


def extract_track(track: str, batch_size: int, device: torch.device, backbones=BACKBONES) -> Path:
    manifest_path = ROOT / "data" / "processed" / f"{track}.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing prepared manifest: {manifest_path}")
    frame = pd.read_csv(manifest_path).dropna(subset=["text", "image_path", "label", "split"])
    valid_rows = []
    for row in frame.itertuples():
        try:
            with Image.open(row.image_path) as image:
                image.verify()
            valid_rows.append(True)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            LOG.warning("Dropping image-text pair with unreadable image %s: %s", row.image_path, error)
            valid_rows.append(False)
    frame = frame.loc[valid_rows].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No valid rows in {manifest_path}")
    text = frame["text"].astype(str).tolist()
    images = frame["image_path"].astype(str).tolist()

    cache_path = ROOT / "cache" / f"{track}_features.pt"
    cached = None
    if set(backbones) != set(BACKBONES) and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached["sample_ids"] != frame["sample_id"].astype(str).tolist():
            raise ValueError(f"Existing cache rows do not match {manifest_path}; refusing a partial cache update.")
    elif set(backbones) != set(BACKBONES):
        raise FileNotFoundError(f"Partial extraction requires an existing cache: {cache_path}")
    features = dict(cached["features"]) if cached is not None else {}
    for key in backbones:
        if key in {"muril", "labse"}:
            features[key] = text_embeddings(text, key, batch_size, device)
        else:
            features[key] = image_embeddings(images, key, batch_size, device)
    if set(features) != set(BACKBONES):
        raise ValueError(f"Feature cache is incomplete; expected {BACKBONES}, found {tuple(features)}")
    for key, tensor in features.items():
        if tensor.ndim != 2 or tensor.shape[0] != len(frame) or tensor.shape[1] != 768:
            raise ValueError(f"{key} expected shape ({len(frame)}, 768), got {tuple(tensor.shape)}")
        features[key] = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": features,
            "labels": frame["label"].astype(str).tolist(),
            "splits": frame["split"].astype(str).tolist(),
            "sources": frame["source"].astype(str).tolist(),
            "languages": frame["language"].astype(str).tolist(),
            "auxiliary_annotations": {
                column: [
                    None if pd.isna(value) else str(value)
                    for value in frame[column].tolist()
                ]
                for column in AUXILIARY_ANNOTATION_COLUMNS
                if column in frame.columns
            },
            "sample_ids": frame["sample_id"].astype(str).tolist(),
            "texts": text,
            "images": images,
        },
        cache_path,
    )
    return cache_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract the four pretrained feature representations.")
    parser.add_argument("--tracks", nargs="+", choices=("track_a", "track_b"), default=("track_a", "track_b"))
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=BACKBONES)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    seed_everything(args.seed)
    device = runtime_device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")
    configure_vram_budget(device)
    for track in args.tracks:
        path = extract_track(track, args.batch_size, device, args.backbones)
        LOG.info("Saved %s", path)
    if device.type == "cuda":
        LOG.info("GPU: %s", torch.cuda.get_device_name(device))
        LOG.info("Peak reserved VRAM: %.2f GiB", torch.cuda.max_memory_reserved() / 1024**3)


if __name__ == "__main__":
    main()
