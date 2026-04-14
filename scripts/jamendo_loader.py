"""
jamendo_loader.py - Utilities for MTG-Jamendo mel-spectrogram datasets.

Supports both:
- streaming from raw TAR archives
- loading from the extracted shard layout used for faster local training
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf


def encode_multilabel(label_indices: list[list[int]], n_classes: int) -> np.ndarray:
    y = np.zeros((len(label_indices), n_classes), dtype=np.float32)
    for row_idx, labels in enumerate(label_indices):
        for label_idx in labels:
            y[row_idx, label_idx] = 1.0
    return y


def normalize_melspec(mel_spec: np.ndarray) -> np.ndarray:
    """Clip dB range to a stable window and map to [0, 1]."""
    mel_spec = np.asarray(mel_spec, dtype=np.float32)
    mel_spec = np.clip(mel_spec, -80.0, 0.0)
    mel_spec = (mel_spec + 80.0) / 80.0
    return np.clip(mel_spec, 0.0, 1.0)


def crop_melspec(
    mel_spec: np.ndarray,
    crop_frames: int,
    mode: str = "center",
    start_frame: int | None = None,
) -> np.ndarray:
    n_frames = mel_spec.shape[1]
    if n_frames <= crop_frames:
        pad_total = crop_frames - n_frames
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(mel_spec, ((0, 0), (pad_left, pad_right)), mode="constant")

    if start_frame is None:
        if mode == "random":
            start_frame = int(np.random.randint(0, n_frames - crop_frames + 1))
        else:
            start_frame = (n_frames - crop_frames) // 2

    start_frame = max(0, min(start_frame, n_frames - crop_frames))
    return mel_spec[:, start_frame : start_frame + crop_frames]


def fixed_crop_start_positions(n_frames: int, crop_frames: int, num_crops: int) -> list[int]:
    """Spread evaluation crops across the track duration."""
    if num_crops <= 1 or n_frames <= crop_frames:
        return [0]
    max_start = n_frames - crop_frames
    starts = np.linspace(0, max_start, num=num_crops)
    return [int(round(pos)) for pos in starts]


def prepare_melspec_image(
    mel_spec: np.ndarray,
    crop_frames: int = 384,
    mode: str = "center",
    start_frame: int | None = None,
    channels: int = 1,
) -> np.ndarray:
    mel_spec = normalize_melspec(mel_spec)
    mel_spec = crop_melspec(mel_spec, crop_frames=crop_frames, mode=mode, start_frame=start_frame)
    mel_spec = mel_spec[..., np.newaxis]
    if channels == 3:
        mel_spec = np.repeat(mel_spec, 3, axis=-1)
    return mel_spec.astype(np.float32)


class ExtractedMelSpecDataset(tf.keras.utils.Sequence):
    """Load mel-spectrograms from extracted shard folders."""

    def __init__(
        self,
        root_dir: Path,
        sample_map: dict[str, list[int]],
        n_classes: int,
        batch_size: int = 16,
        n_mels: int = 96,
        crop_frames: int = 384,
        mode: str = "train",
        shuffle: bool = True,
        channels: int = 1,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.keys = list(sample_map.keys())
        self.labels = [sample_map[k] for k in self.keys]
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.n_mels = n_mels
        self.crop_frames = crop_frames
        self.mode = mode
        self.shuffle = shuffle
        self.channels = channels
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.keys) / self.batch_size))

    def on_epoch_end(self) -> None:
        self.indices = np.arange(len(self.keys))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def _path_for_key(self, key: str) -> Path:
        shard = str(key)[-2:]
        return self.root_dir / shard / f"{key}.npy"

    def load_melspec(self, key: str) -> np.ndarray:
        return np.load(self._path_for_key(key))

    def prepare_eval_crops(self, key: str, num_crops: int = 3) -> np.ndarray:
        mel_spec = self.load_melspec(key)
        starts = fixed_crop_start_positions(mel_spec.shape[1], self.crop_frames, num_crops)
        crops = [
            prepare_melspec_image(
                mel_spec,
                crop_frames=self.crop_frames,
                start_frame=start,
                channels=self.channels,
            )
            for start in starts
        ]
        return np.asarray(crops, dtype=np.float32)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if np.random.rand() < 0.8:
            img = img + np.random.normal(0.0, 0.01, size=img.shape).astype(np.float32)
        if np.random.rand() < 0.6:
            for _ in range(2):
                freq = int(np.random.randint(0, 12))
                if freq > 0:
                    f0 = int(np.random.randint(0, max(1, img.shape[0] - freq + 1)))
                    img[f0 : f0 + freq, :, :] = 0.0
            for _ in range(2):
                time = int(np.random.randint(0, 32))
                if time > 0:
                    t0 = int(np.random.randint(0, max(1, img.shape[1] - time + 1)))
                    img[:, t0 : t0 + time, :] = 0.0
        return np.clip(img, 0.0, 1.0)

    def _mixup(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(x) < 2 or np.random.rand() >= 0.35:
            return x, y
        lam = np.random.beta(0.3, 0.3, size=len(x)).astype(np.float32)
        lam_x = lam[:, None, None, None]
        lam_y = lam[:, None]
        perm = np.random.permutation(len(x))
        mixed_x = lam_x * x + (1.0 - lam_x) * x[perm]
        mixed_y = lam_y * y + (1.0 - lam_y) * y[perm]
        return mixed_x.astype(np.float32), mixed_y.astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x_batch: list[np.ndarray] = []
        y_batch: list[list[int]] = []

        for i in batch_idx:
            key = self.keys[i]
            path = self._path_for_key(key)
            if not path.exists():
                continue

            mel_spec = np.load(path)
            crop_mode = "random" if self.mode == "train" else "center"
            image = prepare_melspec_image(
                mel_spec,
                crop_frames=self.crop_frames,
                mode=crop_mode,
                channels=self.channels,
            )
            if self.mode == "train":
                image = self._augment(image)

            x_batch.append(image)
            y_batch.append(self.labels[i])

        if not x_batch:
            return (
                np.zeros((0, self.n_mels, self.crop_frames, self.channels), dtype=np.float32),
                np.zeros((0, self.n_classes), dtype=np.float32),
            )

        x = np.asarray(x_batch, dtype=np.float32)
        y = encode_multilabel(y_batch, self.n_classes)
        if self.mode == "train":
            x, y = self._mixup(x, y)
        return x, y


class TAR_StreamDataset(tf.keras.utils.Sequence):
    """Stream mel-spectrograms directly from TAR files."""

    def __init__(
        self,
        tar_dir: Path,
        track_ids: list[str],
        labels: list[list[int]],
        n_classes: int,
        batch_size: int = 32,
        n_mels: int = 96,
        crop_frames: int = 384,
        mode: str = "train",
        shuffle: bool = True,
        channels: int = 1,
    ) -> None:
        super().__init__()
        self.tar_dir = Path(tar_dir)
        self.track_ids = track_ids
        self.labels = labels
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.n_mels = n_mels
        self.crop_frames = crop_frames
        self.mode = mode
        self.shuffle = shuffle
        self.channels = channels
        self._build_tar_index()
        self.on_epoch_end()

    def _build_tar_index(self) -> None:
        self.tar_index: Dict[str, tuple[Path, str]] = {}
        tar_files = sorted(self.tar_dir.glob("raw_30s_melspecs-*.tar"))
        for tar_path in tar_files:
            try:
                with tarfile.open(tar_path, "r") as tar:
                    for member in tar.getmembers():
                        if member.name.endswith(".npy"):
                            track_id = Path(member.name).stem
                            self.tar_index[track_id] = (tar_path, member.name)
            except Exception as exc:
                print(f"Warning: Could not read {tar_path}: {exc}")

    def _load_npy_from_tar(self, track_id: str) -> np.ndarray:
        tar_path, member_name = self.tar_index[track_id]
        with tarfile.open(tar_path, "r") as tar:
            member = tar.getmember(member_name)
            file_obj = tar.extractfile(member)
            if file_obj is None:
                raise FileNotFoundError(member_name)
            return np.load(io.BytesIO(file_obj.read()))

    def __len__(self) -> int:
        return int(np.ceil(len(self.track_ids) / self.batch_size))

    def on_epoch_end(self) -> None:
        self.indices = np.arange(len(self.track_ids))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x_batch: list[np.ndarray] = []
        y_batch: list[list[int]] = []

        for i in batch_idx:
            track_id = self.track_ids[i]
            try:
                mel_spec = self._load_npy_from_tar(track_id)
                crop_mode = "random" if self.mode == "train" else "center"
                image = prepare_melspec_image(
                    mel_spec,
                    crop_frames=self.crop_frames,
                    mode=crop_mode,
                    channels=self.channels,
                )
                x_batch.append(image)
                y_batch.append(self.labels[i])
            except Exception as exc:
                print(f"Warning: Could not load {track_id}: {exc}")

        if not x_batch:
            return (
                np.zeros((0, self.n_mels, self.crop_frames, self.channels), dtype=np.float32),
                np.zeros((0, self.n_classes), dtype=np.float32),
            )

        x = np.asarray(x_batch, dtype=np.float32)
        y = encode_multilabel(y_batch, self.n_classes)
        return x, y


def load_raw30s_metadata_rows(metadata_path: Path) -> list[dict]:
    rows: list[dict] = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            rows.append(
                {
                    "track_id": parts[0],
                    "artist_id": parts[1],
                    "album_id": parts[2],
                    "path": parts[3],
                    "duration": parts[4],
                    "tags": parts[5:],
                }
            )
    return rows


def build_splits_from_metadata(
    metadata_path: Path,
    available_ids: set[str] | None = None,
    tag_type: str = "genre",
    min_label_count: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Dict[str, Dict]:
    np.random.seed(random_seed)
    rows = load_raw30s_metadata_rows(metadata_path)

    raw_samples: list[tuple[str, list[str]]] = []
    tag_counts: dict[str, int] = {}

    for row in rows:
        track_id = row["track_id"].replace("track_", "")
        if available_ids is not None and track_id not in available_ids:
            continue
        filtered = []
        for tag in row["tags"]:
            if tag.startswith(f"{tag_type}---"):
                filtered.append(tag.split("---", 1)[1])
        if not filtered:
            continue
        filtered = sorted(set(filtered))
        for tag in filtered:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        raw_samples.append((track_id, filtered))

    kept_tags = {tag for tag, count in tag_counts.items() if count >= min_label_count}
    samples: list[tuple[str, list[str]]] = []
    all_tags: set[str] = set()
    for track_id, tags in raw_samples:
        filtered = [tag for tag in tags if tag in kept_tags]
        if not filtered:
            continue
        all_tags.update(filtered)
        samples.append((track_id, filtered))

    label_names = sorted(all_tags)
    label_to_idx = {label: idx for idx, label in enumerate(label_names)}
    encoded = [(track_id, [label_to_idx[tag] for tag in tags]) for track_id, tags in samples]

    n_total = len(encoded)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    splits = {}
    for split_name, idx_array in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        split_dict = {}
        for i in idx_array:
            track_id, labels = encoded[i]
            split_dict[track_id] = labels
        splits[split_name] = split_dict

    splits["label_names"] = label_names
    splits["tag_type"] = tag_type
    return splits


def save_splits(splits: Dict, output_path: Path) -> None:
    with open(output_path, "w") as handle:
        json.dump(splits, handle, indent=2)


def load_splits(splits_path: Path) -> Dict:
    with open(splits_path, "r") as handle:
        return json.load(handle)
