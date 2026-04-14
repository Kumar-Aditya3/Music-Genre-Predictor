"""
Supervisor for the autonomous MTG-Jamendo audio-low -> PANNs pipeline.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import TRAIN_LOG_PANNS_PIPELINE


ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = Path("d:/jamendo_audio_low")
EXTRACT_DIR = Path("d:/jamendo_audio_low_extracted")
EXTRACT_STATE = ROOT / "outputs" / "logs" / "extract_audio_low_state.json"
PANNS_STATE = ROOT / "outputs" / "logs" / "extract_embeddings_panns_state.json"
PIPELINE_LOG = TRAIN_LOG_PANNS_PIPELINE
POLL_SECONDS = 15
TOTAL_SHARDS = 100

log = logging.getLogger(__name__)


def configure_logging() -> None:
    PIPELINE_LOG.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in list(log.handlers):
        log.removeHandler(handler)
    file_handler = logging.FileHandler(PIPELINE_LOG)
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    log.setLevel(logging.INFO)


def read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def extraction_complete() -> bool:
    state = read_json(EXTRACT_STATE, {"extracted": [], "deleted": []})
    pending = list(DOWNLOAD_DIR.glob("*.tar")) + list(DOWNLOAD_DIR.glob("*.partial"))
    return (
        len(set(state.get("extracted", []))) >= TOTAL_SHARDS
        and len(set(state.get("deleted", []))) >= TOTAL_SHARDS
        and len(pending) == 0
    )


def embeddings_complete() -> bool:
    state = read_json(PANNS_STATE, {"completed_shards": [], "deleted_audio_shards": []})
    remaining_dirs = [p for p in EXTRACT_DIR.iterdir()] if EXTRACT_DIR.exists() else []
    shard_dirs = [p for p in remaining_dirs if p.is_dir() and p.name.isdigit() and len(p.name) == 2]
    return (
        len(set(state.get("completed_shards", []))) >= TOTAL_SHARDS
        and len(set(state.get("deleted_audio_shards", []))) >= TOTAL_SHARDS
        and len(shard_dirs) == 0
    )


def prepare_fresh_run_if_needed() -> None:
    shard_dirs = [p for p in EXTRACT_DIR.iterdir()] if EXTRACT_DIR.exists() else []
    shard_dirs = [p for p in shard_dirs if p.is_dir() and p.name.isdigit() and len(p.name) == 2]
    pending = list(DOWNLOAD_DIR.glob("*.tar")) + list(DOWNLOAD_DIR.glob("*.partial"))
    embed_state = read_json(PANNS_STATE, {"completed_shards": []})
    has_embeddings = len(set(embed_state.get("completed_shards", []))) > 0
    if shard_dirs or pending or has_embeddings:
        return
    extract_state = read_json(EXTRACT_STATE, {"extracted": [], "deleted": []})
    if len(set(extract_state.get("extracted", []))) >= TOTAL_SHARDS:
        log.info("Resetting stale extraction state for a fresh autonomous run")
        EXTRACT_STATE.unlink(missing_ok=True)
        PANNS_STATE.unlink(missing_ok=True)


def launch(script_name: str, *args: str) -> subprocess.Popen:
    cmd = [sys.executable, str(ROOT / "scripts" / script_name), *args]
    return subprocess.Popen(cmd, cwd=ROOT)


def terminate_if_running(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()


def main() -> int:
    configure_logging()
    log.info("Starting autonomous audio-low to PANNs pipeline")
    prepare_fresh_run_if_needed()

    downloader = None
    extractor = None
    panns_worker = None
    classifier = None
    try:
        if not extraction_complete():
            log.info("Launching downloader and rolling extractor")
            downloader = launch("download_audio_low_resilient.py")
            extractor = launch("extract_audio_low_rolling.py")
        else:
            log.info("DOWNLOAD_COMPLETE")
            log.info("EXTRACTION_COMPLETE")

        extraction_marked = extraction_complete()
        panns_started = False
        embeddings_marked = embeddings_complete()
        classifier_started = False

        if extraction_marked:
            log.info("DOWNLOAD_COMPLETE")
            log.info("EXTRACTION_COMPLETE")
        if embeddings_marked:
            log.info("PANN_STAGE_STARTED")
            log.info("EMBEDDINGS_COMPLETE")

        while True:
            if downloader is not None and downloader.poll() not in (None, 0):
                log.error("Downloader failed with code %s", downloader.returncode)
                return 1

            if extraction_complete() and not extraction_marked:
                extraction_marked = True
                log.info("DOWNLOAD_COMPLETE")
                log.info("EXTRACTION_COMPLETE")
                terminate_if_running(extractor)

            if extraction_marked and not embeddings_marked and not panns_started:
                log.info("PANN_STAGE_STARTED")
                panns_worker = launch("extract_embeddings_panns_rolling.py")
                panns_started = True

            if panns_worker is not None and panns_worker.poll() not in (None, 0):
                log.error("PANNs embedding worker failed with code %s", panns_worker.returncode)
                return 1

            if panns_started and embeddings_complete() and not embeddings_marked:
                embeddings_marked = True
                log.info("EMBEDDINGS_COMPLETE")
                terminate_if_running(panns_worker)

            if embeddings_marked and not classifier_started:
                log.info("CLASSIFIER_TRAINING_STARTED")
                classifier = launch("train_panns_classifier.py")
                classifier_started = True

            if classifier_started:
                if classifier is None:
                    return 1
                if classifier.poll() is None:
                    time.sleep(POLL_SECONDS)
                    continue
                if classifier.returncode != 0:
                    log.error("PANNs classifier training failed with code %s", classifier.returncode)
                    return 1
                log.info("PIPELINE_COMPLETE")
                return 0

            time.sleep(POLL_SECONDS)
    finally:
        terminate_if_running(downloader)
        terminate_if_running(extractor)
        terminate_if_running(panns_worker)


if __name__ == "__main__":
    raise SystemExit(main())
