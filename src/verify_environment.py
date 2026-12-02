from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import torch


PACKAGES = (
    "torchvision",
    "torchaudio",
    "transformers",
    "timm",
    "sentence_transformers",
    "datasets",
    "huggingface_hub",
    "accelerate",
    "lightgbm",
    "optuna",
    "sklearn",
    "scipy",
    "pandas",
    "numpy",
    "openpyxl",
    "PIL",
    "emoji",
    "matplotlib",
    "seaborn",
    "tqdm",
    "pptx",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Python dependencies and CUDA execution.")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    report = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "packages": {name: importlib.util.find_spec(name) is not None for name in PACKAGES},
    }
    if torch.cuda.is_available():
        device = torch.device("cuda")
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["vram_bytes"] = torch.cuda.get_device_properties(device).total_memory
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            result = torch.ones((64, 64), device=device) @ torch.ones((64, 64), device=device)
        report["fp16_autocast_smoke"] = bool(torch.isfinite(result).all().item())
        del result
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=2))
    return 0 if (torch.cuda.is_available() or not args.require_cuda) else 2


if __name__ == "__main__":
    raise SystemExit(main())
