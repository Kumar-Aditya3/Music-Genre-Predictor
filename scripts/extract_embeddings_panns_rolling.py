"""
Rolling PANNs embedding extractor for extracted MTG-Jamendo audio-low shards.

Behavior:
- watches extracted shard directories
- loads pretrained PANNs embeddings model
- writes one embedding file per track into data/embeddings_panns
- verifies embedding count for each shard
- deletes source audio shard only after successful verification
- maintains a resumable state file
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    PANNS_CHUNK_HOP_SECONDS,
    PANNS_CHUNK_SECONDS,
    PANNS_EMBED_DIR,
    PANNS_SAMPLE_RATE,
    PANNS_STATE_PATH,
    TRAIN_LOG_PANNS_EMBED,
)


EXTRACT_DIR = Path("d:/jamendo_audio_low_extracted")
STATE_PATH = PANNS_STATE_PATH
LOG_PATH = TRAIN_LOG_PANNS_EMBED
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
        return {"completed_shards": [], "deleted_audio_shards": [], "failed_shards": {}}
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def ensure_panns_package() -> None:
    try:
        import panns_inference  # noqa: F401
    except Exception:
        log.info("Installing panns-inference package")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "panns-inference"])


def ensure_panns_assets() -> None:
    base = Path.home() / "panns_data"
    base.mkdir(parents=True, exist_ok=True)
    labels_path = base / "class_labels_indices.csv"
    checkpoint_path = base / "Cnn14_mAP=0.431.pth"
    assets = [
        (labels_path, "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"),
        (checkpoint_path, "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"),
    ]
    for path, url in assets:
        if path.exists() and path.stat().st_size > 1024:
            continue
        log.info("Downloading PANNs asset %s", path.name)
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)


def load_embedder():
    ensure_panns_assets()
    ensure_panns_package()
    from panns_inference import AudioTagging

    device = "cpu"
    checkpoint = Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
    model = AudioTagging(checkpoint_path=str(checkpoint), device=device)
    return model


def _segment_waveform(y: np.ndarray) -> list[np.ndarray]:
    chunk_len = int(PANNS_CHUNK_SECONDS * PANNS_SAMPLE_RATE)
    hop_len = int(PANNS_CHUNK_HOP_SECONDS * PANNS_SAMPLE_RATE)
    if len(y) <= chunk_len:
        if len(y) < chunk_len:
            y = np.pad(y, (0, chunk_len - len(y)))
        return [y.astype(np.float32)]

    segments = []
    for start in range(0, len(y) - chunk_len + 1, hop_len):
        seg = y[start : start + chunk_len]
        if len(seg) == chunk_len:
            segments.append(seg.astype(np.float32))
    if not segments:
        segments = [y[:chunk_len].astype(np.float32)]
    return segments


def extract_track_embedding(model, audio_path: Path) -> np.ndarray:
    y, _ = librosa.load(audio_path, sr=PANNS_SAMPLE_RATE, mono=True)
    segments = _segment_waveform(y)
    embeddings = []
    for seg in segments:
        clipwise_output, embedding = model.inference(seg[None, :])
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.ndim == 2:
            emb = emb[0]
        embeddings.append(emb)
    return np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)


def shard_audio_files(shard_dir: Path) -> list[Path]:
    return sorted(shard_dir.glob("*.mp3"))


def shard_embedding_path(audio_path: Path) -> Path:
    shard = audio_path.parent.name
    stem = audio_path.name.replace(".low.mp3", "").replace(".mp3", "")
    out_dir = PANNS_EMBED_DIR / shard
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{stem}.npy"


def process_shard(model, shard_dir: Path, state: dict) -> None:
    shard = shard_dir.name
    if shard in state["completed_shards"]:
        return

    audio_files = shard_audio_files(shard_dir)
    if not audio_files:
        raise RuntimeError(f"No audio files found in shard {shard}")

    log.info("Processing shard %s with %d audio files", shard, len(audio_files))
    for idx, audio_path in enumerate(audio_files, start=1):
        out_path = shard_embedding_path(audio_path)
        if out_path.exists():
            continue
        emb = extract_track_embedding(model, audio_path)
        np.save(out_path, emb)
        if idx % 100 == 0 or idx == len(audio_files):
            log.info("Shard %s progress: %d / %d", shard, idx, len(audio_files))

    out_count = len(list((PANNS_EMBED_DIR / shard).glob("*.npy")))
    if out_count != len(audio_files):
        raise RuntimeError(f"Embedding verification failed for shard {shard}: {out_count} != {len(audio_files)}")

    state["completed_shards"].append(shard)
    save_state(state)
    log.info("Shard %s embedding extraction verified (%d files)", shard, out_count)

    for audio_path in audio_files:
        audio_path.unlink(missing_ok=True)
    shard_dir.rmdir()
    if shard not in state["deleted_audio_shards"]:
        state["deleted_audio_shards"].append(shard)
        save_state(state)
    log.info("Deleted source audio shard %s", shard)


def main() -> None:
    configure_logging()
    PANNS_EMBED_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Loading pretrained PANNs embedding model")
    model = load_embedder()
    state = load_state()

    log.info("Watching %s for extracted shard directories", EXTRACT_DIR)
    failed_once: set[str] = set()
    idle_cycles = 0
    while True:
        shard_dirs = sorted([p for p in EXTRACT_DIR.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 2])
        pending = [p for p in shard_dirs if p.name not in state["completed_shards"]]
        if pending:
            idle_cycles = 0
            for shard_dir in pending:
                try:
                    process_shard(model, shard_dir, state)
                    failed_once.discard(shard_dir.name)
                except Exception as exc:
                    state["failed_shards"][shard_dir.name] = str(exc)
                    save_state(state)
                    if shard_dir.name not in failed_once:
                        log.warning("Failed processing shard %s: %s", shard_dir.name, exc)
                        failed_once.add(shard_dir.name)
                    time.sleep(POLL_SECONDS)
        else:
            idle_cycles += 1
            if idle_cycles % 12 == 0:
                log.info(
                    "Waiting for extracted shards. completed=%d deleted=%d present=%d",
                    len(state["completed_shards"]),
                    len(state["deleted_audio_shards"]),
                    len(shard_dirs),
                )
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
