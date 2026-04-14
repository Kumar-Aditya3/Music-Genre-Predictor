"""
Repair a single extracted audio-low shard by re-extracting its tar and deleting the tar on success.

Example:
    python scripts/repair_audio_low_shard.py --tar d:/jamendo_audio_low/raw_30s_audio-low-00.tar --dest d:/jamendo_audio_low_extracted
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tarfile
from pathlib import Path


LOG_PATH = Path("d:/projects/Music-Genre-Classifier/outputs/logs/repair_audio_low_00.log")

log = logging.getLogger(__name__)


def configure_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in list(log.handlers):
        log.removeHandler(handler)
    file_handler = logging.FileHandler(LOG_PATH)
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    log.setLevel(logging.INFO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair one audio-low extracted shard")
    parser.add_argument("--tar", type=Path, required=True, help="Path to the completed tar archive")
    parser.add_argument("--dest", type=Path, required=True, help="Root extraction directory")
    args = parser.parse_args()

    configure_logging()

    tar_path = args.tar
    dest_root = args.dest
    if not tar_path.exists():
        raise FileNotFoundError(f"Tar not found: {tar_path}")

    shard_name = tar_path.stem.split("-")[-1]
    shard_dir = dest_root / shard_name
    temp_backup = dest_root / f"{shard_name}.backup_incomplete"

    log.info("Repairing shard %s from %s", shard_name, tar_path)

    with tarfile.open(tar_path, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        expected_count = len(members)
    log.info("Archive contains %d files", expected_count)

    if temp_backup.exists():
        shutil.rmtree(temp_backup)
    if shard_dir.exists():
        log.info("Moving existing shard directory to backup: %s", temp_backup)
        shutil.move(str(shard_dir), str(temp_backup))

    with tarfile.open(tar_path, "r") as tar:
        log.info("Extracting archive...")
        tar.extractall(path=dest_root)

    actual_count = sum(1 for p in shard_dir.rglob("*") if p.is_file()) if shard_dir.exists() else 0
    if actual_count != expected_count:
        raise RuntimeError(f"Repair extraction mismatch: expected {expected_count}, found {actual_count}")

    log.info("Extraction verified: %d files", actual_count)
    if temp_backup.exists():
        shutil.rmtree(temp_backup)
        log.info("Removed backup of incomplete shard")

    size_gib = tar_path.stat().st_size / (1024 ** 3)
    tar_path.unlink()
    log.info("Deleted repaired tar %s (%.2f GiB)", tar_path.name, size_gib)
    log.info("Shard repair complete.")


if __name__ == "__main__":
    main()
