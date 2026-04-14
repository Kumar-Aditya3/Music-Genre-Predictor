"""
Resilient downloader for MTG-Jamendo raw_30s/audio-low archives.

Features:
- resumes partial downloads with HTTP Range requests when possible
- retries transient DNS / connection / timeout failures
- validates downloaded tar files with official sha256 sums
- skips files that are already complete
"""

from __future__ import annotations

import csv
import hashlib
import sys
import time
from pathlib import Path

import requests


MIRRORS = [
    "https://essentia.upf.edu/documentation/datasets/mtg-jamendo/raw_30s/audio-low",
    "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low",
]
OUTPUT_DIR = Path("d:/jamendo_audio_low")
SHA_FILE = Path("d:/mtg_melspecs/mtg-repo/data/download/raw_30s_audio-low_sha256_tars.txt")
EXTRACT_DIR = Path("d:/jamendo_audio_low_extracted")
EXTRACT_STATE_FILE = Path("d:/projects/Music-Genre-Classifier/outputs/logs/extract_audio_low_state.json")
CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 8
REQUEST_TIMEOUT = 30


def load_checksums(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return [(row[1], row[0]) for row in csv.reader(handle, delimiter=" ")]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_extracted_filenames() -> set[str]:
    extracted: set[str] = set()
    if EXTRACT_STATE_FILE.exists():
        try:
            import json

            payload = json.loads(EXTRACT_STATE_FILE.read_text())
            extracted.update(payload.get("extracted", []))
        except Exception:
            pass

    if EXTRACT_DIR.exists():
        for shard_dir in EXTRACT_DIR.iterdir():
            if shard_dir.is_dir() and shard_dir.name.isdigit() and len(shard_dir.name) == 2:
                extracted.add(f"raw_30s_audio-low-{shard_dir.name}.tar")

    return extracted


def build_worklist(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    extracted = load_extracted_filenames()
    checksum_map = dict(records)

    partial_records: list[tuple[str, str]] = []
    for partial in sorted(OUTPUT_DIR.glob("*.tar.partial")):
        filename = partial.name.removesuffix(".partial")
        if filename in checksum_map and filename not in extracted:
            partial_records.append((filename, checksum_map[filename]))

    remaining_records = [
        (filename, expected_sha)
        for filename, expected_sha in records
        if filename not in extracted and filename not in {name for name, _ in partial_records}
    ]
    return partial_records + remaining_records


def remote_size(url: str) -> int | None:
    response = requests.head(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
    response.raise_for_status()
    total = response.headers.get("Content-Length")
    return int(total) if total is not None else None


def download_one(filename: str, expected_sha: str) -> bool:
    destination = OUTPUT_DIR / filename
    partial_destination = OUTPUT_DIR / f"{filename}.partial"

    if destination.exists():
        current_sha = sha256_file(destination)
        if current_sha == expected_sha:
            print(f"Skipping {filename} (checksum OK)", flush=True)
            return True

    for attempt in range(1, MAX_RETRIES + 1):
        mirror = MIRRORS[(attempt - 1) % len(MIRRORS)]
        url = f"{mirror}/{filename}"
        try:
            existing = partial_destination.stat().st_size if partial_destination.exists() else 0
            total = remote_size(url)

            if total is not None and existing == total:
                current_sha = sha256_file(partial_destination)
                if current_sha == expected_sha:
                    partial_destination.replace(destination)
                    print(f"Skipping {filename} (already complete)", flush=True)
                    return True
                partial_destination.unlink(missing_ok=True)
                existing = 0

            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            mode = "ab" if existing > 0 else "wb"
            print(f"[Attempt {attempt}/{MAX_RETRIES}] {filename} via {mirror}", flush=True)
            response = requests.get(url, stream=True, timeout=REQUEST_TIMEOUT, headers=headers, allow_redirects=True)
            response.raise_for_status()

            expected_total = total if total is not None else 0
            downloaded = existing
            with partial_destination.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if expected_total:
                        pct = downloaded / expected_total * 100
                        print(
                            f"\r  {downloaded / 1e9:7.2f} GB / {expected_total / 1e9:7.2f} GB ({pct:5.1f}%)",
                            end="",
                            flush=True,
                        )
            print("", flush=True)

            current_sha = sha256_file(partial_destination)
            if current_sha != expected_sha:
                print(f"Checksum mismatch for {filename}; retrying", flush=True)
                partial_destination.unlink(missing_ok=True)
                time.sleep(min(20, attempt * 2))
                continue

            destination.unlink(missing_ok=True)
            partial_destination.replace(destination)
            print(f"Completed {filename}", flush=True)
            return True
        except Exception as exc:
            print(f"\nAttempt {attempt} failed for {filename}: {exc}", flush=True)
            time.sleep(min(20, attempt * 2))

    return False


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_checksums(SHA_FILE)
    worklist = build_worklist(records)
    print(f"Starting resilient audio-low download into {OUTPUT_DIR}", flush=True)
    print(f"Archives to process: {len(records)}", flush=True)
    print(f"Remaining archives this run: {len(worklist)}", flush=True)

    failures: list[str] = []
    for filename, expected_sha in worklist:
        ok = download_one(filename, expected_sha)
        if not ok:
            failures.append(filename)
            print(f"Failed after retries: {filename}", flush=True)
            break

    if failures:
        print("Download stopped with failures:", " ".join(failures), flush=True)
        return 1

    print("All audio-low archives are present and validated.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
