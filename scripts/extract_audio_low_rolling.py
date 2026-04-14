"""
Extract MTG-Jamendo raw_30s/audio-low TAR files as they appear, then delete them.

This is designed to run alongside the official downloader:
- waits for completed *.tar files in the download directory
- extracts each archive into a destination directory
- deletes the tar after successful extraction
- keeps a small JSON state file for resume safety
"""

from __future__ import annotations

import json
import logging
import sys
import tarfile
import time
from pathlib import Path


DOWNLOAD_DIR = Path("d:/jamendo_audio_low")
EXTRACT_DIR = Path("d:/jamendo_audio_low_extracted")
LOG_PATH = Path("d:/projects/Music-Genre-Classifier/outputs/logs/extract_audio_low.log")
STATE_PATH = Path("d:/projects/Music-Genre-Classifier/outputs/logs/extract_audio_low_state.json")
POLL_SECONDS = 10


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


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"extracted": [], "deleted": []}
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def extract_tar(tar_path: Path, state: dict) -> None:
    if tar_path.name in state["extracted"]:
        return
    log.info("Extracting %s", tar_path.name)
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=EXTRACT_DIR)
    state["extracted"].append(tar_path.name)
    save_state(state)
    log.info("Finished extracting %s", tar_path.name)

    tar_size_gib = tar_path.stat().st_size / (1024 ** 3)
    tar_path.unlink(missing_ok=True)
    if tar_path.name not in state["deleted"]:
        state["deleted"].append(tar_path.name)
        save_state(state)
    log.info("Deleted %s (%.2f GiB freed)", tar_path.name, tar_size_gib)


def main() -> None:
    configure_logging()
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Watching %s for completed audio-low tar files", DOWNLOAD_DIR)
    log.info("Extraction target: %s", EXTRACT_DIR)

    state = load_state()
    idle_cycles = 0
    failed_once: set[str] = set()

    while True:
        tar_files = sorted(DOWNLOAD_DIR.glob("*.tar"))
        pending = [p for p in tar_files if p.name not in state["extracted"]]

        if pending:
            idle_cycles = 0
            for tar_path in pending:
                try:
                    extract_tar(tar_path, state)
                    failed_once.discard(tar_path.name)
                except Exception as exc:
                    if tar_path.name not in failed_once:
                        log.warning("Failed extracting %s: %s", tar_path.name, exc)
                        failed_once.add(tar_path.name)
                    time.sleep(POLL_SECONDS)
        else:
            idle_cycles += 1
            if idle_cycles % 12 == 0:
                log.info(
                    "Waiting for archives. extracted=%d deleted=%d present=%d",
                    len(state["extracted"]),
                    len(state["deleted"]),
                    len(tar_files),
                )
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
