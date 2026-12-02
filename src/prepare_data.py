from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from common import LABELS, ROOT, normalize_label, normalize_text

LOG = logging.getLogger("prepare_data")
SUPPORTED_TABLES = {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TEXT_COLUMNS = ("text", "ocr", "ocr text", "text_ocr", "meme_text", "transcription", "captions", "caption", "content")
IMAGE_COLUMNS = (
    "image",
    "image_path",
    "image_name",
    "image name",
    "filename",
    "file_name",
    "img",
    "img_name",
    "image_url",
)
LABEL_COLUMNS = ("sentiment", "sentiment_label", "label_sentiment", "label", "overall_sentiment", "overall")
AUXILIARY_ANNOTATION_COLUMNS = ("humour", "sarcastic", "offensive", "motivational")
EXCLUDED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}
MAX_SCAN_DEPTH = 5


def candidate_roots() -> list[Path]:
    candidates = [
        ROOT / "raw_datasets",
        ROOT / "DATASET",
        ROOT,
        ROOT.parent,
        Path.home() / "Downloads",
    ]
    return list(dict.fromkeys(path.resolve() for path in candidates if path.exists()))


def iter_files(roots: Iterable[Path], suffixes: set[str]):
    seen: set[Path] = set()
    for root in roots:
        for current, dirs, names in os.walk(root):
            if len(Path(current).relative_to(root).parts) >= MAX_SCAN_DEPTH:
                dirs[:] = []
                continue
            dirs[:] = [name for name in dirs if name not in EXCLUDED_DIRS]
            for name in names:
                path = Path(current, name)
                if path.suffix.casefold() not in suffixes:
                    continue
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                yield resolved


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", encoding_errors="replace")
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(content, dict):
        content = content.get("data", content.get("records", content))
    return pd.DataFrame(content)


def find_column(columns: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {str(column).strip().casefold(): str(column) for column in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def index_images(roots: Iterable[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in iter_files(roots, IMAGE_SUFFIXES):
        result.setdefault(path.name.casefold(), path)
        result.setdefault(path.stem.casefold(), path)
    return result


def inspect_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        LOG.warning("Skipping missing or corrupt image: %s", path)
        return False


def resolve_image(value: object, image_index: dict[str, Path]) -> Path | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    raw = str(value).strip()
    if not raw or raw.casefold() == "nan":
        return None
    candidate = Path(raw)
    if candidate.is_file() and inspect_image(candidate):
        return candidate.resolve()
    for key in (candidate.name.casefold(), candidate.stem.casefold()):
        found = image_index.get(key)
        if found is not None and inspect_image(found):
            return found.resolve()
    return None


def resolve_row_image(row: pd.Series, image_col: str, image_index: dict[str, Path], table_path: Path, source: str):
    resolved = resolve_image(row.get(image_col), image_index)
    if resolved is not None or source != "memotion3":
        return resolved

    image_id_col = find_column(row.index, ("unnamed: 0", "image_id", "image id", "index"))
    if image_id_col is None:
        return None
    try:
        image_id_value = float(row.get(image_id_col))
        if not image_id_value.is_integer():
            return None
        image_id = int(image_id_value)
    except (TypeError, ValueError):
        return None

    dataset_root = next(
        (parent for parent in (table_path.parent, *table_path.parents) if parent.name.casefold() == "memotion3"),
        None,
    )
    if dataset_root is None:
        return None
    table_name = table_path.stem.casefold()
    if "test" in table_name:
        split_dir, image_dir = "test", "testImages"
    elif "val" in table_name or "valid" in table_name:
        split_dir, image_dir = "validation", "valImages"
    else:
        split_dir, image_dir = "train", "trainImages"
    candidate = dataset_root / "images" / split_dir / image_dir / f"{image_id}.jpg"
    return candidate.resolve() if candidate.is_file() and inspect_image(candidate) else None


def image_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_rows(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    train, remaining = train_test_split(
        frame,
        test_size=0.30,
        random_state=seed,
        stratify=frame["label"],
    )
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=seed,
        stratify=remaining["label"],
    )
    train = train.assign(split="train")
    validation = validation.assign(split="validation")
    test = test.assign(split="test")
    return pd.concat((train, validation, test), ignore_index=True)


def build_track_b(frame: pd.DataFrame) -> pd.DataFrame:
    if "track_b_label" not in frame.columns or not frame["track_b_label"].notna().all():
        raise ValueError("Track B requires a valid independent label on every included row.")
    track_b = frame.copy()
    track_b["label"] = track_b["track_b_label"]
    return track_b.drop(columns=["track_b_label"])


def discover_rows(roots: list[Path], track_b_label_column: str | None):
    image_index = index_images(roots)
    records: list[dict[str, object]] = []
    skipped: list[str] = []
    stats = {
        "annotation_rows": 0,
        "valid_pairs_before_deduplication": 0,
        "invalid_rows": 0,
        "duplicate_image_rows": 0,
    }
    for table_path in iter_files(roots, SUPPORTED_TABLES):
        path_key = str(table_path).casefold()
        if not any(key in path_key for key in ("raw_datasets", "dataset", "memotion", "memosen")):
            continue
        try:
            source_frame = read_table(table_path)
        except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as error:
            LOG.warning("Could not read %s: %s", table_path, error)
            skipped.append(str(table_path))
            continue
        text_col = find_column(source_frame.columns, TEXT_COLUMNS)
        image_col = find_column(source_frame.columns, IMAGE_COLUMNS)
        label_col = find_column(source_frame.columns, LABEL_COLUMNS)
        if not text_col or not image_col or not label_col:
            continue
        stats["annotation_rows"] += len(source_frame)
        source = "memosen" if "memosen" in str(table_path).casefold() else "memotion3"
        alternate_col = (
            find_column(source_frame.columns, (track_b_label_column.casefold(),))
            if track_b_label_column
            else None
        )
        if alternate_col and alternate_col.casefold() == label_col.casefold():
            LOG.error("Track B label column must differ from the raw Track A label column in %s", table_path)
            alternate_col = None
        for row_number, row in source_frame.iterrows():
            text = normalize_text(row.get(text_col, ""))
            label = normalize_label(row.get(label_col))
            image_path = resolve_row_image(row, image_col, image_index, table_path, source)
            if not text or label not in LABELS or image_path is None:
                stats["invalid_rows"] += 1
                continue
            record: dict[str, object] = {
                "sample_id": f"{source}:{table_path.stem}:{row_number}",
                "source": source,
                "language": "Bengali" if source == "memosen" else "Hinglish",
                "text": text,
                "image_path": str(image_path),
                "image_sha256": image_digest(image_path),
                "label": label,
                "raw_label": str(row.get(label_col)),
            }
            for annotation_name in AUXILIARY_ANNOTATION_COLUMNS:
                annotation_col = find_column(source_frame.columns, (annotation_name,))
                if annotation_col and pd.notna(row.get(annotation_col)):
                    record[annotation_name] = str(row.get(annotation_col)).strip()
            if alternate_col:
                alt_label = normalize_label(row.get(alternate_col))
                if alt_label in LABELS:
                    record["track_b_label"] = alt_label
            records.append(record)
            stats["valid_pairs_before_deduplication"] += 1
    frame = pd.DataFrame.from_records(records)
    if not frame.empty:
        frame = frame.drop_duplicates(subset=["image_sha256"], keep="first").reset_index(drop=True)
    stats["duplicate_image_rows"] = stats["valid_pairs_before_deduplication"] - len(frame)
    return frame, skipped, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover, validate, and split licensed meme datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--track-b-label-column",
        help="Existing, independently annotated label column. No automatic relabeling is performed.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    roots = candidate_roots()
    LOG.info("Searching dataset roots: %s", ", ".join(map(str, roots)))
    frame, skipped, stats = discover_rows(roots, args.track_b_label_column)
    if frame.empty:
        LOG.error(
            "No valid image-text-label rows found. The dataset archives may require authorized access; "
            "the discovered Memotion archive is encrypted and the cloned repositories contain no data."
        )
        return 2
    if frame["label"].value_counts().min() < 3:
        LOG.error("Each class needs at least three valid examples for stratified 70/15/15 splits.")
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    track_a = split_rows(frame, args.seed)
    track_a.to_csv(args.output_dir / "track_a.csv", index=False)
    for split, group in track_a.groupby("split"):
        group.to_csv(args.output_dir / f"track_a_{split}.csv", index=False)

    report: dict[str, object] = {
        "track_a_rows": int(len(track_a)),
        **stats,
        "source_counts": track_a["source"].value_counts().to_dict(),
        "track_a_class_counts": track_a["label"].value_counts().to_dict(),
        "track_a_split_counts": track_a["split"].value_counts().to_dict(),
        "raw_label_counts_by_source": {
            source: group["raw_label"].value_counts().to_dict()
            for source, group in track_a.groupby("source")
        },
        "auxiliary_annotation_counts_by_source": {
            source: {
                column: group[column].dropna().value_counts().to_dict()
                for column in AUXILIARY_ANNOTATION_COLUMNS
                if column in group.columns
            }
            for source, group in track_a.groupby("source")
        },
        "three_class_label_mapping": {
            "very_negative": "negative",
            "very_positive": "positive",
        },
        "skipped_tables": skipped,
        "track_b_status": "not produced: independently annotated labels not supplied",
    }
    if "track_b_label" in frame.columns and frame["track_b_label"].notna().all():
        track_b = build_track_b(frame)
        track_b = split_rows(track_b, args.seed)
        track_b.to_csv(args.output_dir / "track_b.csv", index=False)
        for split, group in track_b.groupby("split"):
            group.to_csv(args.output_dir / f"track_b_{split}.csv", index=False)
        report["track_b_status"] = "produced from supplied independent label column"
    (args.output_dir / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Prepared Track A: %s; report: %s", len(track_a), args.output_dir / "data_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
