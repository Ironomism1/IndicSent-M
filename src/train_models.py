from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    LABELS,
    ROOT,
    SEEDS,
    amp_context,
    check_vram_budget,
    configure_vram_budget,
    runtime_device,
    seed_everything,
)
from models import CrossSE, GMU, ResidualMLP, SmoothedFocalLoss

LOG = logging.getLogger("train_models")
EPOCHS = 50
PATIENCE = 7


def load_cache(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing feature cache: {path}. Run prepare_data.py and extract_features.py first.")
    return torch.load(path, map_location="cpu", weights_only=False)


def combine_modalities(features: dict[str, torch.Tensor]):
    text = torch.cat((features["muril"], features["labse"]), dim=1).float()
    image = torch.cat((features["siglip"], features["vit"]), dim=1).float()
    return text, image


def metric_report(y_true, probabilities):
    predictions = probabilities.argmax(axis=1)
    class_f1 = f1_score(y_true, predictions, labels=np.arange(len(LABELS)), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "per_class_f1": {LABELS[i]: float(score) for i, score in enumerate(class_f1)},
    }


def source_metric_reports(y_true, probabilities: dict[str, np.ndarray], sources) -> dict[str, dict]:
    y_true = np.asarray(y_true)
    sources = np.asarray(sources)
    reports = {}
    for source in np.unique(sources):
        mask = sources == source
        source_results = {}
        for model_name, values in probabilities.items():
            report = metric_report(y_true[mask], values[mask])
            report["examples"] = int(mask.sum())
            source_results[model_name] = report
        reports[str(source)] = source_results
    return reports


def forward_model(model, kind: str, batch):
    if kind in {"crossse", "gmu"}:
        return model(batch[0], batch[1])
    return model(batch[0]), None


def predict(model, kind: str, values, device):
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(values[0]), 64):
            batch = tuple(value[start : start + 64].to(device) for value in values)
            with amp_context(device):
                logits, _ = forward_model(model, kind, batch)
            batches.append(torch.softmax(logits.float(), dim=-1).cpu())
    return torch.cat(batches).numpy()


def fit_torch(kind, train_values, y_train, valid_values, y_valid, seed, device, save_path):
    seed_everything(seed)
    if kind == "text":
        model = ResidualMLP(train_values[0].shape[1]).to(device)
    elif kind == "image":
        model = ResidualMLP(train_values[0].shape[1]).to(device)
    elif kind == "crossse":
        model = CrossSE().to(device)
    elif kind == "gmu":
        model = GMU().to(device)
    else:
        raise ValueError(f"Unsupported torch model: {kind}")
    class_counts = torch.bincount(y_train, minlength=len(LABELS)).float()
    class_weights = (class_counts.sum() / class_counts.clamp_min(1)).to(device)
    class_weights = class_weights / class_weights.mean()
    criterion = SmoothedFocalLoss(class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    dataset = TensorDataset(*(value.float() for value in train_values), y_train)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=generator)
    best_f1 = -1.0
    best_state = None
    stale_epochs = 0

    for epoch in range(EPOCHS):
        model.train()
        for batch in loader:
            batch = tuple(value.to(device) for value in batch)
            values, targets = batch[:-1], batch[-1]
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device):
                logits, _ = forward_model(model, kind, values)
                loss = criterion(logits.float(), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        validation_probabilities = predict(model, kind, valid_values, device)
        val_f1 = f1_score(y_valid.numpy(), validation_probabilities.argmax(axis=1), average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {kind} seed {seed}")
    model.load_state_dict(best_state)
    torch.save({"kind": kind, "seed": seed, "state_dict": best_state}, save_path)
    if device.type == "cuda":
        check_vram_budget()
    return model, best_f1


def interaction_features(text: np.ndarray, image: np.ndarray):
    return np.concatenate((text, image, np.abs(text - image), text * image), axis=1)


def fit_lightgbm(train_text, train_image, y_train, valid_text, valid_image, seed: int):
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise RuntimeError("LightGBM is required for the ensemble; install requirements.txt.") from error
    train_interactions = interaction_features(train_text.numpy(), train_image.numpy())
    valid_interactions = interaction_features(valid_text.numpy(), valid_image.numpy())
    pca = PCA(n_components=min(128, train_interactions.shape[0] - 1, train_interactions.shape[1]), random_state=seed)
    reduced_train = pca.fit_transform(train_interactions)
    reduced_valid = pca.transform(valid_interactions)
    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(LABELS),
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=6,
        verbosity=-1,
        random_state=seed,
    )
    model.fit(reduced_train, y_train.numpy())
    return model, pca, reduced_valid


def calibrate_probabilities(validation_probabilities, y_validation, trials: int):
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("Optuna is required for validation-only calibration; install requirements.txt.") from error
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        multipliers = np.asarray([trial.suggest_float(f"class_{i}", 0.5, 2.0) for i in range(len(LABELS))])
        adjusted = validation_probabilities * multipliers
        adjusted /= np.maximum(adjusted.sum(axis=1, keepdims=True), 1e-12)
        predicted = adjusted.argmax(axis=1)
        acc = accuracy_score(y_validation, predicted)
        macro = f1_score(y_validation, predicted, average="macro", zero_division=0)
        return (acc + macro) / 2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=trials)
    return np.asarray([study.best_params[f"class_{i}"] for i in range(len(LABELS))]), float(study.best_value)


def write_metrics_workbook(all_results: dict, output_path: Path):
    rows = []
    protocol_rows = []
    source_rows = []
    for track_name, track_result in all_results.items():
        protocol = track_result.get("protocol", {})
        protocol_rows.append(
            {
                "Track": track_name,
                "Test examples": protocol.get("test_examples"),
                "Sources": json.dumps(protocol.get("source_counts", {}), ensure_ascii=False),
                "Languages": json.dumps(protocol.get("language_counts", {}), ensure_ascii=False),
                "Calibration data": protocol.get("calibration_data"),
                "Test used for selection": protocol.get("test_used_for_model_selection"),
            }
        )
        for source, source_models in protocol.get("source_test_metrics", {}).items():
            for model_name, test in source_models.items():
                source_rows.append(
                    {
                        "Track": track_name,
                        "Source": source,
                        "Model": model_name,
                        "Examples": test.get("examples"),
                        "Accuracy": test["accuracy"],
                        "Precision (macro)": test["precision_macro"],
                        "Recall (macro)": test["recall_macro"],
                        "Macro-F1": test["macro_f1"],
                        "Weighted-F1": test["weighted_f1"],
                        **{f"F1 ({label})": test["per_class_f1"][label] for label in LABELS},
                    }
                )
        for model_name, model_result in track_result.items():
            if not isinstance(model_result, dict) or "test" not in model_result:
                continue
            test = model_result["test"]
            rows.append(
                {
                    "Track": track_name,
                    "Model": model_name,
                    "Accuracy": test["accuracy"],
                    "Precision (macro)": test["precision_macro"],
                    "Recall (macro)": test["recall_macro"],
                    "Macro-F1": test["macro_f1"],
                    "Weighted-F1": test["weighted_f1"],
                    **{f"F1 ({label})": test["per_class_f1"][label] for label in LABELS},
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Test metrics", index=False)
        pd.DataFrame(protocol_rows).to_excel(writer, sheet_name="Protocol", index=False)
        pd.DataFrame(source_rows).to_excel(writer, sheet_name="Source test metrics", index=False)


def train_track(track: str, trials: int, device: torch.device):
    cache = load_cache(ROOT / "cache" / f"{track}_features.pt")
    text, image = combine_modalities(cache["features"])
    labels = LabelEncoder().fit(LABELS)
    y = torch.tensor(labels.transform(cache["labels"]), dtype=torch.long)
    split = np.asarray(cache["splits"])
    indices = {name: np.flatnonzero(split == name) for name in ("train", "validation", "test")}
    for name, ids in indices.items():
        if len(ids) == 0:
            raise ValueError(f"{track} has no {name} rows.")
    if set(y[indices["train"]].tolist()) != set(range(len(LABELS))):
        raise ValueError(f"{track} training split must contain all three sentiment classes.")
    values = {"text": (text,), "image": (image,), "crossse": (text, image), "gmu": (text, image)}
    results: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}

    for kind in ("text", "image"):
        model, val_f1 = fit_torch(
            kind,
            tuple(value[indices["train"]] for value in values[kind]),
            y[indices["train"]],
            tuple(value[indices["validation"]] for value in values[kind]),
            y[indices["validation"]],
            SEEDS[0],
            device,
            ROOT / "checkpoints" / f"{track}_{kind}.pt",
        )
        predictions[kind] = predict(model, kind, tuple(value[indices["test"]] for value in values[kind]), device)
        results[kind] = {"validation_macro_f1": val_f1, "test": metric_report(y[indices["test"]].numpy(), predictions[kind])}
        del model

    cross_val_predictions, cross_test_predictions = [], []
    for seed in SEEDS:
        model, val_f1 = fit_torch(
            "crossse",
            tuple(value[indices["train"]] for value in values["crossse"]),
            y[indices["train"]],
            tuple(value[indices["validation"]] for value in values["crossse"]),
            y[indices["validation"]],
            seed,
            device,
            ROOT / "checkpoints" / f"{track}_crossse_seed{seed}.pt",
        )
        cross_val_predictions.append(predict(model, "crossse", tuple(value[indices["validation"]] for value in values["crossse"]), device))
        cross_test_predictions.append(predict(model, "crossse", tuple(value[indices["test"]] for value in values["crossse"]), device))
        del model
    predictions["crossse"] = np.mean(cross_test_predictions, axis=0)
    results["crossse"] = {
        "validation_macro_f1": float(np.mean([
            f1_score(y[indices["validation"]].numpy(), p.argmax(axis=1), average="macro", zero_division=0)
            for p in cross_val_predictions
        ])),
        "test": metric_report(y[indices["test"]].numpy(), predictions["crossse"]),
    }

    gmu, gmu_val_f1 = fit_torch(
        "gmu",
        tuple(value[indices["train"]] for value in values["gmu"]),
        y[indices["train"]],
        tuple(value[indices["validation"]] for value in values["gmu"]),
        y[indices["validation"]],
        SEEDS[0],
        device,
        ROOT / "checkpoints" / f"{track}_gmu.pt",
    )
    gmu_val = predict(gmu, "gmu", tuple(value[indices["validation"]] for value in values["gmu"]), device)
    gmu_test = predict(gmu, "gmu", tuple(value[indices["test"]] for value in values["gmu"]), device)
    del gmu
    predictions["gmu"] = gmu_test
    text_np, image_np = text.numpy(), image.numpy()
    lgbm, pca, lgbm_validation_features = fit_lightgbm(
        text[indices["train"]], image[indices["train"]], y[indices["train"]],
        text[indices["validation"]], image[indices["validation"]], SEEDS[0],
    )
    lgbm_val = lgbm.predict_proba(lgbm_validation_features)
    lgbm_test_features = pca.transform(interaction_features(text_np[indices["test"]], image_np[indices["test"]]))
    lgbm_test = lgbm.predict_proba(lgbm_test_features)
    lgbm_classes = lgbm.classes_
    if not np.array_equal(lgbm_classes, np.arange(len(LABELS))):
        raise ValueError("LightGBM did not return probabilities for all three classes.")
    import joblib

    joblib.dump(lgbm, ROOT / "checkpoints" / f"{track}_lightgbm.joblib")
    joblib.dump(pca, ROOT / "checkpoints" / f"{track}_pca.joblib")
    val_ensemble = np.mean((np.mean(cross_val_predictions, axis=0), gmu_val, lgbm_val), axis=0)
    test_ensemble = np.mean((predictions["crossse"], gmu_test, lgbm_test), axis=0)
    multipliers, calibration_score = calibrate_probabilities(val_ensemble, y[indices["validation"]].numpy(), trials)
    calibrated_test = test_ensemble * multipliers
    calibrated_test /= np.maximum(calibrated_test.sum(axis=1, keepdims=True), 1e-12)
    predictions["ensemble"] = calibrated_test
    results["gmu"] = {"validation_macro_f1": gmu_val_f1, "test": metric_report(y[indices["test"]].numpy(), gmu_test)}
    results["ensemble"] = {
        "validation_objective": calibration_score,
        "validation_class_multipliers": multipliers.tolist(),
        "test": metric_report(y[indices["test"]].numpy(), calibrated_test),
    }
    results["protocol"] = {
        "calibration_data": "validation only",
        "test_used_for_model_selection": False,
        "test_examples": int(len(indices["test"])),
        "source_counts": pd.Series(cache["sources"]).value_counts().to_dict(),
        "language_counts": pd.Series(cache["languages"]).value_counts().to_dict(),
        "test_sample_ids": [cache["sample_ids"][index] for index in indices["test"]],
        "source_test_metrics": source_metric_reports(
            y[indices["test"]].numpy(),
            predictions,
            np.asarray(cache["sources"])[indices["test"]],
        ),
    }

    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    metrics_path = result_dir / "metrics_summary.json"
    all_results = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    all_results[track] = results
    metrics_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    write_metrics_workbook(all_results, result_dir / "benchmark_comparison.xlsx")
    torch.save(
        {
            "sample_ids": [cache["sample_ids"][index] for index in indices["test"]],
            "texts": [cache["texts"][index] for index in indices["test"]],
            "images": [cache["images"][index] for index in indices["test"]],
            "labels": y[indices["test"]].numpy(),
            "probabilities": predictions,
        },
        result_dir / f"predictions_{track}.pt",
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="Train unimodal, CrossSE, and validation-calibrated ensemble models.")
    parser.add_argument("--tracks", nargs="+", choices=("track_a", "track_b"), default=("track_a", "track_b"))
    parser.add_argument("--optuna-trials", type=int, default=200)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    device = runtime_device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")
    configure_vram_budget(device)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for track in args.tracks:
        results = train_track(track, args.optuna_trials, device)
        LOG.info("%s: %s", track, json.dumps({name: row.get("test") for name, row in results.items() if isinstance(row, dict)}))


if __name__ == "__main__":
    main()
