from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acquire_datasets import safe_extract
from common import normalize_label, normalize_text
from generate_deliverables import create_paper, create_slides
from models import CrossSE, GMU, SmoothedFocalLoss
from prepare_data import build_track_b, discover_rows, split_rows
from train_models import source_metric_reports, write_metrics_workbook


class PipelineTests(unittest.TestCase):
    def test_normalization_preserves_indic_scripts_and_punctuation(self):
        result = normalize_text("नमस्ते বাংলা!! https://example.org @handle 😀")
        self.assertIn("नमस्ते বাংলা!!", result)
        self.assertNotIn("https://", result)
        self.assertNotIn("@handle", result)
        self.assertIn(":", result)
        self.assertEqual(normalize_text(float("nan")), "")
        self.assertEqual(normalize_text(pd.NA), "")

    def test_label_normalization_does_not_infer_numeric_labels(self):
        self.assertEqual(normalize_label(" POSITIVE "), "positive")
        self.assertEqual(normalize_label("very_positive"), "positive")
        self.assertEqual(normalize_label("very_negative"), "negative")
        self.assertEqual(normalize_label("neutral"), "neutral")
        self.assertIsNone(normalize_label("1"))

    def test_stratified_split_is_70_15_15(self):
        frame = pd.DataFrame({"label": ["negative"] * 20 + ["neutral"] * 20 + ["positive"] * 20})
        split = split_rows(frame, seed=42)
        self.assertEqual(split["split"].value_counts().to_dict(), {"train": 42, "validation": 9, "test": 9})
        self.assertEqual(set(split.groupby("split")["label"].nunique()), {3})

    def test_discovers_only_valid_image_text_label_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "memotion3"
            images = root / "images"
            images.mkdir(parents=True)
            Image.new("RGB", (8, 8), color="red").save(images / "meme.jpg")
            pd.DataFrame(
                [
                    {"text": "नमस्ते!!", "image": "meme.jpg", "sentiment": "Positive", "reviewed": "Negative"},
                    {"text": "bad row", "image": "missing.jpg", "sentiment": "Negative", "reviewed": "Neutral"},
                ]
            ).to_csv(root / "annotations.csv", index=False)
            frame, skipped, stats = discover_rows([root, root.parent], "reviewed")
            self.assertEqual(len(frame), 1)
            self.assertEqual(frame.iloc[0]["label"], "positive")
            self.assertEqual(frame.iloc[0]["text"], "नमस्ते!!")
            self.assertEqual(skipped, [])
            self.assertEqual(stats["annotation_rows"], 2)
            self.assertEqual(stats["valid_pairs_before_deduplication"], 1)
            track_b = build_track_b(frame)
            self.assertEqual(track_b.iloc[0]["label"], "negative")
            self.assertNotIn("track_b_label", track_b.columns)

    def test_memotion_archive_rows_resolve_local_numeric_image_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "raw_datasets" / "memotion3"
            image_dir = dataset / "images" / "train" / "trainImages"
            annotation_dir = dataset / "annotations"
            image_dir.mkdir(parents=True)
            annotation_dir.mkdir(parents=True)
            Image.new("RGB", (8, 8), color="blue").save(image_dir / "0.jpg")
            pd.DataFrame(
                [
                    {
                        "Unnamed: 0": 0,
                        "image_url": "https://example.org/images",
                        "ocr": "meme text",
                        "overall": "very_positive",
                        "sarcastic": "twisted_meaning",
                    }
                ]
            ).to_csv(annotation_dir / "train.csv", index=False)
            frame, skipped, _ = discover_rows([Path(temporary)], None)
            self.assertEqual(len(frame), 1)
            self.assertEqual(frame.iloc[0]["label"], "positive")
            self.assertEqual(frame.iloc[0]["raw_label"], "very_positive")
            self.assertEqual(frame.iloc[0]["sarcastic"], "twisted_meaning")
            self.assertEqual(Path(frame.iloc[0]["image_path"]), (image_dir / "0.jpg").resolve())
            self.assertEqual(skipped, [])

    def test_safe_archive_extraction_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("../escaped.txt", "not allowed")
            with self.assertRaisesRegex(RuntimeError, "Unsafe archive path"):
                safe_extract(archive, root / "extracted")

    def test_multimodal_model_dimensions_and_gate(self):
        text = torch.randn(2, 1536)
        image = torch.randn(2, 1536)
        cross = CrossSE()
        logits, gate = cross(text, image)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue(torch.allclose(gate.sum(dim=1), torch.ones(2), atol=1e-6))
        gmu_logits, gmu_gate = GMU()(text, image)
        self.assertEqual(tuple(gmu_logits.shape), (2, 3))
        self.assertEqual(tuple(gmu_gate.shape), (2, 512))

    def test_focal_loss_has_finite_gradients(self):
        logits = torch.randn(4, 3, requires_grad=True)
        loss = SmoothedFocalLoss(torch.ones(3))(logits, torch.tensor([0, 1, 2, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_metrics_workbook_exports_test_and_protocol_sheets(self):
        test = {
            "accuracy": 0.6,
            "precision_macro": 0.6,
            "recall_macro": 0.6,
            "macro_f1": 0.6,
            "weighted_f1": 0.6,
            "per_class_f1": {label: 0.6 for label in ("negative", "neutral", "positive")},
        }
        results = {
            "track_a": {
                "text": {"test": test},
                "protocol": {
                    "test_examples": 10,
                    "source_counts": {"memosen": 10},
                    "language_counts": {"Bengali": 10},
                    "calibration_data": "validation only",
                    "test_used_for_model_selection": False,
                    "source_test_metrics": {
                        "memosen": {
                            "text": {
                                **test,
                                "examples": 10,
                            }
                        }
                    },
                },
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.xlsx"
            write_metrics_workbook(results, path)
            with pd.ExcelFile(path) as workbook:
                self.assertEqual(
                    workbook.sheet_names,
                    ["Test metrics", "Protocol", "Source test metrics"],
                )
            metrics = pd.read_excel(path, sheet_name="Test metrics")
            self.assertEqual(metrics.iloc[0]["Macro-F1"], 0.6)
            source_metrics = pd.read_excel(path, sheet_name="Source test metrics")
            self.assertEqual(source_metrics.iloc[0]["Examples"], 10)

    def test_source_metrics_use_only_each_source_subset(self):
        labels = np.asarray([0, 1, 1, 0])
        probabilities = {
            "text": np.eye(3)[[0, 1, 0, 1]],
        }
        reports = source_metric_reports(
            labels,
            probabilities,
            np.asarray(["memosen", "memosen", "memotion3", "memotion3"]),
        )
        self.assertEqual(reports["memosen"]["text"]["examples"], 2)
        self.assertEqual(reports["memosen"]["text"]["accuracy"], 1.0)
        self.assertEqual(reports["memotion3"]["text"]["examples"], 2)
        self.assertEqual(reports["memotion3"]["text"]["accuracy"], 0.0)

    def test_deliverables_are_generated_only_for_both_sources(self):
        test_metrics = {
            "accuracy": 0.6123,
            "precision_macro": 0.6,
            "recall_macro": 0.6,
            "macro_f1": 0.6,
            "weighted_f1": 0.61,
            "per_class_f1": {label: 0.6 for label in ("negative", "neutral", "positive")},
        }
        track = {
            "protocol": {"source_counts": {"memotion3": 5, "memosen": 5}},
            **{
                model: {"test": test_metrics}
                for model in ("text", "image", "crossse", "ensemble")
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper = root / "IndicSent.tex"
            slides = root / "IndicSent.pptx"
            create_paper({"track_a": track}, paper)
            create_slides({"track_a": track}, slides)
            self.assertIn("0.6123", paper.read_text(encoding="utf-8"))
            from pptx import Presentation

            self.assertEqual(len(Presentation(slides).slides), 10)
        with self.assertRaisesRegex(ValueError, "requires both"):
            create_paper({"track_a": {"protocol": {"source_counts": {"memosen": 10}}}}, Path("unused.tex"))


if __name__ == "__main__":
    unittest.main()
