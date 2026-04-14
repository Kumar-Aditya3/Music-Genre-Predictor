"""
train_mel_logreg.py - Cached, calibrated multi-label baseline over pooled mel statistics.

Designed for CPU-only training on the extracted MTG-Jamendo mel set:
- builds a reusable feature cache for all split tracks
- supports top-K or all-label training
- trains one-vs-rest logistic regression with feature standardization
- tunes per-label thresholds on validation data
- writes metrics, model artifacts, and a progress log
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
MEL_ROOT = Path("d:/jamendo_melspecs_from_audio_low")
OUTPUTS = ROOT / "outputs"
LOG_DIR = OUTPUTS / "logs"
FEATURE_CACHE = OUTPUTS / "mel_feature_cache.npz"
FEATURE_KEYS = OUTPUTS / "mel_feature_cache_keys.json"
LOG_PATH = LOG_DIR / "train_mel_logreg.log"

log = logging.getLogger(__name__)


def configure_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    for handler in list(log.handlers):
        log.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(LOG_PATH)
    stream_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    log.setLevel(logging.INFO)


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text())


def select_labels(train_map: dict[str, list[int]], label_names: list[str], top_k: int) -> tuple[list[int], list[str]]:
    counts = np.zeros(len(label_names), dtype=np.int64)
    for labels in train_map.values():
        counts[labels] += 1
    if top_k <= 0 or top_k >= len(label_names):
        selected = list(range(len(label_names)))
    else:
        selected = sorted(int(i) for i in np.argsort(counts)[-top_k:])
    return selected, [label_names[i] for i in selected]


def filter_split(sample_map: dict[str, list[int]], selected: list[int]) -> dict[str, list[int]]:
    selected_set = set(selected)
    reindex = {old: new for new, old in enumerate(selected)}
    filtered: dict[str, list[int]] = {}
    for key, labels in sample_map.items():
        kept = [reindex[label] for label in labels if label in selected_set]
        if kept:
            filtered[key] = kept
    return filtered


def encode_labels(sample_map: dict[str, list[int]], n_classes: int) -> np.ndarray:
    y = np.zeros((len(sample_map), n_classes), dtype=np.int32)
    for row, labels in enumerate(sample_map.values()):
        y[row, labels] = 1
    return y


def mel_path(track_id: str) -> Path:
    return MEL_ROOT / track_id[-2:] / f"{track_id}.npy"


def _chunk_means(mel: np.ndarray, chunks: int = 3) -> np.ndarray:
    splits = np.array_split(mel, chunks, axis=1)
    return np.concatenate([chunk.mean(axis=1) for chunk in splits]).astype(np.float32)


def extract_features(track_id: str) -> np.ndarray:
    mel = np.load(mel_path(track_id)).astype(np.float32)
    delta = np.diff(mel, axis=1)
    delta2 = np.diff(delta, axis=1) if delta.shape[1] > 1 else np.zeros_like(delta)
    parts = [
        mel.mean(axis=1),
        mel.std(axis=1),
        np.percentile(mel, 10, axis=1),
        np.percentile(mel, 50, axis=1),
        np.percentile(mel, 90, axis=1),
        delta.mean(axis=1),
        delta.std(axis=1),
        delta2.mean(axis=1),
        delta2.std(axis=1),
        _chunk_means(mel, chunks=3),
        np.asarray(
            [
                float(mel.mean()),
                float(mel.std()),
                float(np.percentile(mel, 10)),
                float(np.percentile(mel, 90)),
                float(mel.shape[1]),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(parts).astype(np.float32)


def all_split_keys(splits: dict) -> list[str]:
    keys = set()
    for split_name in ("train", "val", "test"):
        keys.update(splits[split_name].keys())
    return sorted(keys)


def build_or_load_feature_cache(keys: list[str], force_rebuild: bool = False) -> tuple[np.ndarray, list[str]]:
    if FEATURE_CACHE.exists() and FEATURE_KEYS.exists() and not force_rebuild:
        payload = np.load(FEATURE_CACHE)
        cached_keys = json.loads(FEATURE_KEYS.read_text())
        if cached_keys == keys:
            log.info("Loaded feature cache from %s", FEATURE_CACHE)
            return payload["x"], cached_keys
        log.info("Feature cache keys differ from current splits; rebuilding cache")

    log.info("Building mel feature cache for %d tracks", len(keys))
    rows = []
    for idx, key in enumerate(keys, start=1):
        rows.append(extract_features(key))
        if idx % 500 == 0 or idx == len(keys):
            log.info("Feature cache progress: %d / %d tracks", idx, len(keys))
    x = np.asarray(rows, dtype=np.float32)
    np.savez_compressed(FEATURE_CACHE, x=x)
    FEATURE_KEYS.write_text(json.dumps(keys))
    log.info("Saved feature cache to %s", FEATURE_CACHE)
    return x, keys


def build_xy_from_cache(
    sample_map: dict[str, list[int]],
    n_classes: int,
    x_cache: np.ndarray,
    key_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    keys = list(sample_map.keys())
    x = x_cache[[key_to_idx[k] for k in keys]]
    y = encode_labels(sample_map, n_classes)
    return x, y


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    thresholds = np.full(y_true.shape[1], 0.2, dtype=np.float32)
    candidates = np.arange(0.05, 0.51, 0.05)
    for class_idx in range(y_true.shape[1]):
        if y_true[:, class_idx].sum() == 0:
            continue
        best_threshold = 0.2
        best_score = -1.0
        for threshold in candidates:
            pred = (y_prob[:, class_idx] >= threshold).astype(np.int32)
            pos_rate = float(np.mean(pred))
            if pos_rate <= 0.0 or pos_rate >= 0.5:
                continue
            score = f1_score(y_true[:, class_idx], pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[class_idx] = best_threshold
    return thresholds


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= thresholds[None, :]).astype(np.int32)
    pr_values = [
        average_precision_score(y_true[:, idx], y_prob[:, idx])
        for idx in range(y_true.shape[1])
        if y_true[:, idx].sum() > 0
    ]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "pr_auc_macro": float(np.mean(pr_values)) if pr_values else 0.0,
        "mean_prob": float(np.mean(y_prob)),
        "pos_rate": float(np.mean(y_pred)),
    }


def predict_probabilities(clf: OneVsRestClassifier, x: np.ndarray) -> np.ndarray:
    return np.column_stack([est.predict_proba(x)[:, 1] for est in clf.estimators_])


def artifact_paths(tag: str) -> tuple[Path, Path, Path]:
    model = OUTPUTS / f"model_mel_logreg_{tag}.joblib"
    thresholds = OUTPUTS / f"thresholds_mel_logreg_{tag}.json"
    metrics = OUTPUTS / f"metrics_eval_mel_logreg_{tag}.json"
    return model, thresholds, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a calibrated multi-label logistic baseline on pooled mel statistics")
    parser.add_argument("--splits", type=Path, default=Path("data/splits_jamendo.json"))
    parser.add_argument("--top-k", type=int, default=0, help="Use 0 for all labels, or a positive number for top-K labels")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--c", type=float, default=2.0)
    args = parser.parse_args()

    configure_logging()
    tag = "all" if args.top_k <= 0 else f"top{args.top_k}"
    model_path, thresholds_path, metrics_path = artifact_paths(tag)

    splits = load_splits(args.splits)
    selected, selected_names = select_labels(splits["train"], splits["label_names"], args.top_k)
    train_map = filter_split(splits["train"], selected)
    val_map = filter_split(splits["val"], selected)
    test_map = filter_split(splits["test"], selected)

    log.info("Training mel-logreg baseline for %s labels", len(selected_names))
    log.info("Train samples: %d | Val samples: %d | Test samples: %d", len(train_map), len(val_map), len(test_map))

    keys = all_split_keys({"train": train_map, "val": val_map, "test": test_map})
    x_cache, cache_keys = build_or_load_feature_cache(keys, force_rebuild=args.force_rebuild_cache)
    key_to_idx = {key: idx for idx, key in enumerate(cache_keys)}

    x_train, y_train = build_xy_from_cache(train_map, len(selected), x_cache, key_to_idx)
    x_val, y_val = build_xy_from_cache(val_map, len(selected), x_cache, key_to_idx)
    x_test, y_test = build_xy_from_cache(test_map, len(selected), x_cache, key_to_idx)

    clf = OneVsRestClassifier(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        solver="liblinear",
                        max_iter=1000,
                        class_weight="balanced",
                        C=args.c,
                    ),
                ),
            ]
        ),
        n_jobs=-1,
    )
    log.info("Fitting one-vs-rest logistic regression")
    clf.fit(x_train, y_train)

    log.info("Scoring validation split")
    val_prob = predict_probabilities(clf, x_val)
    thresholds = tune_thresholds(y_val, val_prob)
    val_metrics = evaluate(y_val, val_prob, thresholds)
    log.info("Validation metrics: %s", json.dumps(val_metrics))

    log.info("Scoring test split")
    test_prob = predict_probabilities(clf, x_test)
    test_metrics = evaluate(y_test, test_prob, thresholds)
    log.info("Test metrics: %s", json.dumps(test_metrics))

    payload = {
        "model": "mel_logreg",
        "label_mode": tag,
        "selected_labels": selected_names,
        "train_samples": int(len(train_map)),
        "val_samples": int(len(val_map)),
        "test_samples": int(len(test_map)),
        "feature_dim": int(x_train.shape[1]),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

    joblib.dump({"model": clf, "selected_labels": selected_names}, model_path)
    thresholds_path.write_text(json.dumps({"thresholds": thresholds.tolist(), "labels": selected_names}, indent=2))
    metrics_path.write_text(json.dumps(payload, indent=2))

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
