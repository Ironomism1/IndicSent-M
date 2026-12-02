from __future__ import annotations

import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import emoji
except ImportError:
    emoji = None


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("negative", "neutral", "positive")
SEEDS = (42, 102, 2026)
MAX_PROCESS_VRAM_BYTES = int(2.5 * 1024**3)
_PROCESS_VRAM_BUDGET_BYTES = MAX_PROCESS_VRAM_BYTES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if bool(np.isnan(value)):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value)
    if text.strip().casefold() in {"<na>", "nan", "none"}:
        return ""
    text = unicodedata.normalize("NFKC", text)
    if emoji is not None:
        text = emoji.demojize(text, language="en")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\w)@[\w.]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(value: Any) -> str | None:
    label = str(value).strip().casefold()
    aliases = {
        "negative": "negative",
        "neg": "negative",
        "very_negative": "negative",
        "very negative": "negative",
        "neutral": "neutral",
        "neu": "neutral",
        "positive": "positive",
        "pos": "positive",
        "very_positive": "positive",
        "very positive": "positive",
    }
    return aliases.get(label)


def runtime_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)


def check_vram_budget() -> None:
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        free, _ = torch.cuda.mem_get_info(0)
        total_used = total - free
        process_reserved = torch.cuda.max_memory_reserved(0)
        if total_used > MAX_PROCESS_VRAM_BYTES:
            raise RuntimeError(
                f"Total GPU use is {total_used / 1024**3:.2f} GiB, above the "
                f"{MAX_PROCESS_VRAM_BYTES / 1024**3:.1f} GiB cap."
            )
        if process_reserved > _PROCESS_VRAM_BUDGET_BYTES:
            raise RuntimeError(
                f"Process reserved {process_reserved / 1024**3:.2f} GiB, above its "
                f"{_PROCESS_VRAM_BUDGET_BYTES / 1024**3:.2f} GiB budget."
            )


def configure_vram_budget(device: torch.device) -> None:
    global _PROCESS_VRAM_BUDGET_BYTES
    if device.type != "cuda":
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(index).total_memory
    free, _ = torch.cuda.mem_get_info(index)
    total_used = total - free
    _PROCESS_VRAM_BUDGET_BYTES = min(MAX_PROCESS_VRAM_BYTES, MAX_PROCESS_VRAM_BYTES - total_used)
    if _PROCESS_VRAM_BUDGET_BYTES <= 0:
        raise RuntimeError(
            f"Other GPU processes already use {total_used / 1024**3:.2f} GiB, "
            f"exceeding the {MAX_PROCESS_VRAM_BYTES / 1024**3:.1f} GiB total cap."
        )
    fraction = min(1.0, _PROCESS_VRAM_BUDGET_BYTES / total)
    torch.cuda.set_per_process_memory_fraction(fraction, index)


def ensure_directories() -> None:
    for folder in ("data/processed", "cache", "checkpoints", "results/figures", "paper", "slides"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
