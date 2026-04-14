"""
Extract MTG-Jamendo mel-spectrogram TAR files with a rolling delete buffer.

This keeps peak disk usage low:
1. Extract tar N into the destination folder
2. Verify extraction for tar N
3. Delete tar N-1

The current tar is never deleted until the next tar has been extracted.
The final tar is deleted after all extractions complete successfully.

Run:
    python scripts/extract_melspec_tars_rolling.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tarfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import LOG_DIR, MTG_TAR_DIR


DEFAULT_DEST_DIR = Path("d:/mtg_melspecs/extracted_raw_30s_melspecs")
STATE_PATH = LOG_DIR / "extract_melspec_tars_rolling_state.json"
LOG_PATH = LOG_DIR / "extract_melspec_tars_rolling.log"


log = logging.getLogger(__name__)


def configure_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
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


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"completed": [], "deleted": []}
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def tar_members_count(tar_path: Path) -> int:
    with tarfile.open(tar_path, "r") as tar:
        return sum(1 for member in tar.getmembers() if member.isfile() and member.name.endswith(".npy"))


def extracted_members_count(dest_dir: Path, tar_path: Path) -> int:
    stem = tar_path.stem.split("-")[-1]
    shard_dir = dest_dir / stem
    if not shard_dir.exists():
        return 0
    return sum(1 for _ in shard_dir.rglob("*.npy"))


def extract_tar(tar_path: Path, dest_dir: Path) -> None:
    expected = tar_members_count(tar_path)
    log.info("Extracting %s (%d expected .npy files)", tar_path.name, expected)
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=dest_dir)

    actual = extracted_members_count(dest_dir, tar_path)
    if actual != expected:
        raise RuntimeError(
            f"Verification failed for {tar_path.name}: expected {expected} files, found {actual} in destination"
        )
    log.info("Verified %s (%d files extracted)", tar_path.name, actual)


def delete_tar(tar_path: Path, state: dict) -> None:
    if not tar_path.exists():
        if tar_path.name not in state["deleted"]:
            state["deleted"].append(tar_path.name)
            save_state(state)
        return

    size_gib = tar_path.stat().st_size / (1024 ** 3)
    tar_path.unlink()
    log.info("Deleted %s (%.2f GiB freed)", tar_path.name, size_gib)

    if tar_path.name not in state["deleted"]:
        state["deleted"].append(tar_path.name)
        save_state(state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rolling extractor for MTG mel-spectrogram TAR files")
    parser.add_argument("--src", type=Path, default=MTG_TAR_DIR, help="Directory containing raw_30s_melspecs-*.tar")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST_DIR, help="Extraction destination directory")
    parser.add_argument("--keep-final-tar", action="store_true", help="Do not delete the final TAR after success")
    args = parser.parse_args()

    configure_logging()

    src_dir = Path(args.src)
    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    tar_files = sorted(src_dir.glob("raw_30s_melspecs-*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No raw_30s_melspecs-*.tar files found in {src_dir}")

    state = load_state()
    completed = set(state.get("completed", []))

    log.info("Source directory: %s", src_dir)
    log.info("Destination directory: %s", dest_dir)
    log.info("Found %d TAR files", len(tar_files))

    previous_completed_tar: Path | None = None

    for tar_path in tar_files:
        if tar_path.name in completed:
            log.info("Skipping already extracted TAR: %s", tar_path.name)
            previous_completed_tar = tar_path
            continue

        extract_tar(tar_path, dest_dir)
        state["completed"].append(tar_path.name)
        save_state(state)
        completed.add(tar_path.name)

        if previous_completed_tar is not None:
            delete_tar(previous_completed_tar, state)

        previous_completed_tar = tar_path

    if previous_completed_tar is not None and not args.keep_final_tar:
        delete_tar(previous_completed_tar, state)

    log.info("Rolling extraction complete.")


if __name__ == "__main__":
    main()
