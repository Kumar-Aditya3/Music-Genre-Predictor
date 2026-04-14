"""
evaluate_jamendo.py - Evaluate multi-label MTG-Jamendo models on extracted mel-spectrograms.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, f1_score

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    METRICS_EVAL_SPECTROTEMP,
    MODEL_PATH_SPECTROTEMP,
    MTG_AUDIOLOW_MEL_DIR,
    THRESHOLDS_PATH_SPECTROTEMP,
)
from scripts.jamendo_loader import ExtractedMelSpecDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def load_thresholds(path: Path, n_classes: int) -> np.ndarray:
    if not path.exists():
        return np.full(n_classes, 0.5, dtype=np.float32)
    payload = json.loads(path.read_text())
    return np.asarray(payload.get("thresholds", [0.5] * n_classes), dtype=np.float32)


def main(model_path: Path, splits_path: Path, thresholds_path: Path, out_path: Path) -> None:
    splits = json.loads(splits_path.read_text())
    n_classes = len(splits["label_names"])
    test_gen = ExtractedMelSpecDataset(
        root_dir=MTG_AUDIOLOW_MEL_DIR,
        sample_map=splits["test"],
        n_classes=n_classes,
        batch_size=24,
        mode="eval",
        shuffle=False,
        channels=1,
    )

    model = tf.keras.models.load_model(model_path)
    thresholds = load_thresholds(thresholds_path, n_classes)

    y_true_all = []
    y_prob_all = []
    for idx in range(len(test_gen)):
        x_batch, y_batch = test_gen[idx]
        if len(x_batch) == 0:
            continue
        y_true_all.append(y_batch)
        y_prob_all.append(model.predict(x_batch, verbose=0))

    y_true = np.vstack(y_true_all)
    y_prob = np.vstack(y_prob_all)
    y_pred = (y_prob >= thresholds[None, :]).astype(np.int32)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    pr_values = []
    for class_idx in range(n_classes):
        if y_true[:, class_idx].sum() > 0:
            pr_values.append(average_precision_score(y_true[:, class_idx], y_prob[:, class_idx]))
    pr_auc_macro = float(np.mean(pr_values)) if pr_values else 0.0

    payload = {
        "model": str(model_path),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "pr_auc_macro": float(pr_auc_macro),
        "test_samples": int(y_true.shape[0]),
        "thresholds_path": str(thresholds_path),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    log.info("Test macro_f1=%.4f micro_f1=%.4f pr_auc_macro=%.4f", macro_f1, micro_f1, pr_auc_macro)
    log.info("Metrics written to %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multi-label MTG-Jamendo model")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH_SPECTROTEMP)
    parser.add_argument("--splits", type=Path, default=Path("data/splits_jamendo.json"))
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH_SPECTROTEMP)
    parser.add_argument("--out", type=Path, default=METRICS_EVAL_SPECTROTEMP)
    args = parser.parse_args()
    main(args.model_path, args.splits, args.thresholds, args.out)
