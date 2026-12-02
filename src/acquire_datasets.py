from __future__ import annotations

import argparse
from getpass import getpass
import logging
import re
import shutil
import subprocess
import time
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener

from common import ROOT

LOG = logging.getLogger("acquire_datasets")
DRIVE_FILES = {
    "memosen": ("12jxFuMz7jtE1kN9fi1ckspgHcKZhkT_B", "MemoSen.zip"),
    "memotion_train_images": ("1jEJ2nf5CDJknq80ogzU-Uyz7jbBi-1LZ", "trainImages.zip"),
    "memotion_validation_images": ("189yDwbXt0fdhz-Zm4bKSlL3-E6M74kKl", "valImages.zip"),
    "memotion_test_images": ("1Q1I3E00H2L6V2fdV-y5796HKbzas2vxF", "testImages.zip"),
}
REPOSITORIES = {
    "memotion3": "https://github.com/Shreyashm16/Memotion-3.0.git",
    "memosen": "https://github.com/eftekhar-hossain/MemoSen.git",
}


def clone_repositories():
    raw = ROOT / "raw_datasets"
    raw.mkdir(parents=True, exist_ok=True)
    for folder, url in REPOSITORIES.items():
        target = raw / folder
        if target.exists():
            continue
        subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)


def public_download(file_id: str, destination: Path, retries: int = 3):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and zipfile.is_zipfile(destination):
        return
    last_error = None
    for attempt in range(retries):
        opener = build_opener(HTTPCookieProcessor(CookieJar()))
        try:
            page_url = f"https://drive.google.com/uc?export=download&id={file_id}"
            response = opener.open(Request(page_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)
            content_type = response.headers.get("Content-Type", "")
            body = response.read(16000) if "html" in content_type.casefold() else None
            if body is not None:
                page = body.decode("utf-8", "replace")
                form = re.search(r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>', page, re.S | re.I)
                if not form or "can't scan this file" not in page.casefold():
                    raise RuntimeError("Drive did not offer the expected public archive confirmation.")
                fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', form.group(2), re.I))
                if fields.get("id") != file_id or fields.get("confirm") != "t":
                    raise RuntimeError("Unexpected Drive confirmation fields; download stopped.")
                download_url = form.group(1) + "?" + urlencode(fields)
                response = opener.open(
                    Request(download_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120
                )
                content_type = response.headers.get("Content-Type", "")
            if "html" in content_type.casefold():
                raise RuntimeError(f"Drive returned a web page instead of a ZIP ({content_type}).")
            if shutil.disk_usage(destination.parent).free < 2 * 1024**3:
                raise OSError("Less than 2 GiB free; refusing a large dataset download.")
            temporary = destination.with_name(destination.name + ".part")
            downloaded = 0
            with temporary.open("wb") as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    downloaded += len(chunk)
            with temporary.open("rb") as stream:
                if stream.read(4) not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
                    temporary.unlink(missing_ok=True)
                    raise RuntimeError("Downloaded file does not have a ZIP signature.")
            temporary.replace(destination)
            LOG.info("Downloaded %s (%s bytes)", destination, downloaded)
            return
        except (OSError, RuntimeError) as error:
            last_error = error
            if attempt + 1 == retries:
                break
            delay = 2**attempt
            LOG.warning("Download %s failed: %s; retrying in %ss", destination.name, error, delay)
            time.sleep(delay)
    raise RuntimeError(f"Unable to download {destination.name}") from last_error


def safe_extract(archive: Path, destination: Path, password: bytes | None = None):
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            resolved_target = (destination / member.filename).resolve()
            if resolved_target != resolved_destination and resolved_destination not in resolved_target.parents:
                raise RuntimeError(f"Unsafe archive path rejected: {member.filename}")
        try:
            for member in source.infolist():
                with source.open(member, pwd=password) as stream:
                    while stream.read(1024 * 1024):
                        pass
        except (RuntimeError, zipfile.BadZipFile) as error:
            raise RuntimeError(f"Unable to validate encrypted ZIP member in {archive}.") from error
        source.extractall(destination, pwd=password)
        LOG.info("Extracted %d entries from %s", len(source.infolist()), archive.name)


def main():
    parser = argparse.ArgumentParser(description="Acquire publicly linked dataset files without bypassing access gates.")
    parser.add_argument("--skip-memotion-images", action="store_true")
    parser.add_argument(
        "--memotion-annotation-archive",
        type=Path,
        help="Path to an owner-authorized encrypted annotation ZIP; its password is prompted securely.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    clone_repositories()

    raw = ROOT / "raw_datasets"
    memosen_archive = raw / "memosen" / "MemoSen.zip"
    public_download(DRIVE_FILES["memosen"][0], memosen_archive)
    memosen_data = raw / "memosen" / "data"
    if not (memosen_data / "Dataset" / "multi-sent.xlsx").exists():
        safe_extract(memosen_archive, memosen_data)

    if not args.skip_memotion_images:
        for key, split in (
            ("memotion_train_images", "train"),
            ("memotion_validation_images", "validation"),
            ("memotion_test_images", "test"),
        ):
            file_id, filename = DRIVE_FILES[key]
            archive = raw / "memotion3" / "archives" / filename
            public_download(file_id, archive)
            destination = raw / "memotion3" / "images" / split
            if not destination.exists() or not any(destination.rglob("*")):
                safe_extract(archive, destination)
    if args.memotion_annotation_archive:
        if not args.memotion_annotation_archive.is_file():
            raise FileNotFoundError(f"Memotion annotation archive not found: {args.memotion_annotation_archive}")
        password = getpass("Password for the authorized Memotion annotation archive: ").encode("utf-8")
        safe_extract(
            args.memotion_annotation_archive,
            raw / "memotion3" / "annotations",
            password=password,
        )
    if not args.memotion_annotation_archive:
        LOG.info(
            "No Memotion annotation archive supplied. Obtain owner-authorized annotations through "
            "https://forms.gle/gHt35gHEpgBtdmA7A."
        )


if __name__ == "__main__":
    main()
