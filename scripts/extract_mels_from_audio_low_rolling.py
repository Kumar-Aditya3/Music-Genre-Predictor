"""
Create mel spectrogram tensors from extracted MTG-Jamendo audio-low shards, then delete the audio shard.

Workflow:
- watch the extracted audio directory for shard folders like 00/, 01/, ...
- compute normalized log-mel spectrograms for every *.low.mp3 file in that shard
- save mel tensors under a mirrored shard layout
- verify file counts
- delete the source audio shard to reclaim space

This script is intended for the CNN+Transformer mel pipeline. Once mel tensors are saved,
the MP3s are no longer needed unless you want to keep an audio-native training path available.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np


AUDIO_ROOT = Path("d:/jamendo_audio_low_extracted")
MEL_ROOT = Path("d:/jamendo_melspecs_from_audio_low")
LOG_PATH = Path("d:/projects/Music-Genre-Classifier/outputs/logs/extract_mels_from_audio_low.log")
STATE_PATH = Path("d:/projects/Music-Genre-Classifier/outputs/logs/extract_mels_from_audio_low_state.json")

SAMPLE_RATE = 22_050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 96
FMIN = 30
FMAX = 11_000
DURATION = 30.0
MAX_WORKERS = 4
POLL_SECONDS = 15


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
        return {"completed_shards": [], "deleted_audio_shards": []}
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def audio_to_mel(audio_path: Path) -> np.ndarray:
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=DURATION)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.clip(mel_db, -80.0, 0.0)
    mel_norm = (mel_db + 80.0) / 80.0
    return mel_norm.astype(np.float16)


def process_one(audio_path: Path, shard_dest: Path) -> tuple[str, bool, str]:
    track_name = audio_path.stem.replace(".low", "")
    out_path = shard_dest / f"{track_name}.npy"
    if out_path.exists():
        return track_name, True, "cached"

    try:
        mel = audio_to_mel(audio_path)
        shard_dest.mkdir(parents=True, exist_ok=True)
        np.save(out_path, mel)
        return track_name, True, "ok"
    except Exception as exc:
        return track_name, False, str(exc)


def process_shard(shard_dir: Path, state: dict) -> None:
    shard_name = shard_dir.name
    if shard_name in state["completed_shards"]:
        return

    audio_files = sorted(shard_dir.glob("*.low.mp3"))
    if not audio_files:
        return

    shard_dest = MEL_ROOT / shard_name
    log.info("Processing shard %s with %d audio files", shard_name, len(audio_files))

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_one, audio_path, shard_dest): audio_path for audio_path in audio_files}
        for future in as_completed(futures):
            track_name, ok, message = future.result()
            if not ok:
                failures.append(f"{track_name}: {message}")

    mel_count = sum(1 for _ in shard_dest.glob("*.npy")) if shard_dest.exists() else 0
    expected = len(audio_files)
    if failures or mel_count != expected:
        log.warning(
            "Shard %s not complete yet. expected=%d mel_files=%d failures=%d",
            shard_name,
            expected,
            mel_count,
            len(failures),
        )
        for failure in failures[:10]:
            log.warning("  %s", failure)
        return

    state["completed_shards"].append(shard_name)
    save_state(state)
    log.info("Shard %s mel extraction verified (%d files)", shard_name, mel_count)

    # Delete source audio shard once the mel files are safely written.
    for audio_file in audio_files:
        audio_file.unlink(missing_ok=True)
    shard_dir.rmdir()
    state["deleted_audio_shards"].append(shard_name)
    save_state(state)
    log.info("Deleted source audio shard %s", shard_name)


def main() -> None:
    configure_logging()
    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)
    MEL_ROOT.mkdir(parents=True, exist_ok=True)

    state = load_state()
    log.info("Watching %s for extracted audio shards", AUDIO_ROOT)
    log.info("Saving mel tensors to %s", MEL_ROOT)

    while True:
        shard_dirs = sorted([p for p in AUDIO_ROOT.iterdir() if p.is_dir() and p.name.isdigit()])
        if not shard_dirs:
            time.sleep(POLL_SECONDS)
            continue

        for shard_dir in shard_dirs:
            try:
                process_shard(shard_dir, state)
            except Exception as exc:
                log.warning("Failed shard %s: %s", shard_dir.name, exc)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
