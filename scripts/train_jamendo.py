"""
train_jamendo.py - Train multi-label genre models on extracted MTG-Jamendo mel-spectrograms.

This version is built around the actual data shape:
- raw log-mel inputs around (96, long_time)
- clipped and normalized to [0, 1]
- random time crops during training
- multi-label sigmoid outputs
- threshold-tuned validation metrics

Recommended model:
    python scripts/train_jamendo.py --model spectrotemporal
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, f1_score
from tensorflow import keras
from tensorflow.keras import layers

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    BATCH_SIZE,
    CNN_BASE_FILTERS,
    CNN_DROPOUT,
    CNN_EPOCHS,
    CNN_L2,
    CNN_LR,
    EARLY_STOP_PATIENCE,
    LOG_DIR,
    METRICS_TRAIN_CNN,
    METRICS_TRAIN_MUSICNN,
    METRICS_TRAIN_MNET,
    METRICS_TRAIN_SPECTROTEMP,
    METRICS_TRAIN_TRANS,
    MODEL_PATH_CNN,
    MODEL_PATH_MUSICNN,
    MODEL_PATH_MNET,
    MODEL_PATH_SPECTROTEMP,
    MODEL_PATH_TRANS,
    MUSICNN_BATCH_SIZE,
    MUSICNN_BRANCH_FILTERS,
    MUSICNN_CROP_FRAMES,
    MUSICNN_DROPOUT,
    MUSICNN_EPOCHS,
    MUSICNN_LR,
    MUSICNN_WEIGHT_DECAY,
    MTG_AUDIOLOW_MEL_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    SPECTROTEMP_BATCH_SIZE,
    SPECTROTEMP_CROP_FRAMES,
    SPECTROTEMP_DROPOUT,
    SPECTROTEMP_EPOCHS,
    SPECTROTEMP_FF_DIM,
    SPECTROTEMP_FILTERS,
    SPECTROTEMP_HEADS,
    SPECTROTEMP_LABEL_SMOOTHING,
    SPECTROTEMP_LR,
    SPECTROTEMP_TRANSFORMER_LAYERS,
    SPECTROTEMP_WEIGHT_DECAY,
    THRESHOLDS_PATH_CNN,
    THRESHOLDS_PATH_MUSICNN,
    THRESHOLDS_PATH_MNET,
    THRESHOLDS_PATH_SPECTROTEMP,
    THRESHOLDS_PATH_TRANS,
    TRAIN_HISTORY_CNN,
    TRAIN_HISTORY_MUSICNN,
    TRAIN_HISTORY_MNET,
    TRAIN_HISTORY_SPECTROTEMP,
    TRAIN_HISTORY_TRANS,
    TRAIN_LOG_CNN,
    TRAIN_LOG_MUSICNN,
    TRAIN_LOG_MNET,
    TRAIN_LOG_SPECTROTEMP,
    TRAIN_LOG_TRANS,
    TRANS_DEPTH,
    TRANS_DROPOUT,
    TRANS_EPOCHS,
    TRANS_HEADS,
    TRANS_LR,
    TRANS_MLP_DIM,
    TRANS_PATCH,
)
from scripts.jamendo_loader import ExtractedMelSpecDataset, encode_multilabel


log = logging.getLogger(__name__)
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class ValidationMetricsCallback(keras.callbacks.Callback):
    """Compute threshold-tuned macro/micro F1 and macro PR-AUC."""

    def __init__(
        self,
        val_gen: ExtractedMelSpecDataset,
        threshold_path: Path,
        monitor: str = "val_pr_auc_macro",
        eval_crops: int = 3,
    ) -> None:
        super().__init__()
        self.val_gen = val_gen
        self.threshold_path = threshold_path
        self.monitor = monitor
        self.eval_crops = eval_crops
        self.best_monitor = -np.inf
        self.best_thresholds: list[float] | None = None
        self.fixed_thresholds = (0.1, 0.2, 0.3, 0.5)

    def _collect_validation(self) -> tuple[np.ndarray, np.ndarray]:
        y_true_all = []
        y_prob_all = []
        batch_size = max(1, self.val_gen.batch_size // max(1, self.eval_crops))
        for start in range(0, len(self.val_gen.keys), batch_size):
            chunk_keys = self.val_gen.keys[start : start + batch_size]
            chunk_labels = self.val_gen.labels[start : start + batch_size]
            crop_batches = []
            valid_labels = []
            for key, labels in zip(chunk_keys, chunk_labels):
                crops = self.val_gen.prepare_eval_crops(key, num_crops=self.eval_crops)
                if len(crops) == 0:
                    continue
                crop_batches.append(crops)
                valid_labels.append(labels)
            if not crop_batches:
                continue

            stacked = np.concatenate(crop_batches, axis=0)
            crop_probs = self.model.predict(stacked, verbose=0)
            split_probs = np.split(crop_probs, len(crop_batches), axis=0)
            averaged = np.asarray([probs.mean(axis=0) for probs in split_probs], dtype=np.float32)
            y_prob_all.append(averaged)
            y_true_all.append(encode_multilabel(valid_labels, self.val_gen.n_classes))
        return np.vstack(y_true_all), np.vstack(y_prob_all)

    @staticmethod
    def _tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
        thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
        candidates = np.arange(0.2, 0.71, 0.05)
        for class_idx in range(y_true.shape[1]):
            if y_true[:, class_idx].sum() == 0:
                continue
            best_threshold = 0.5
            best_score = -1.0
            scores = y_prob[:, class_idx]
            targets = y_true[:, class_idx]
            for threshold in candidates:
                preds = (scores >= threshold).astype(np.int32)
                pos_rate = float(np.mean(preds))
                if pos_rate <= 0.0 or pos_rate >= 0.5:
                    continue
                score = f1_score(targets, preds, zero_division=0)
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
            thresholds[class_idx] = best_threshold
        return thresholds

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        y_true, y_prob = self._collect_validation()
        thresholds = self._tune_thresholds(y_true, y_prob)
        y_pred = (y_prob >= thresholds[None, :]).astype(np.int32)

        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
        pr_values = [
            average_precision_score(y_true[:, idx], y_prob[:, idx])
            for idx in range(y_true.shape[1])
            if y_true[:, idx].sum() > 0
        ]
        pr_auc_macro = float(np.mean(pr_values)) if pr_values else 0.0

        logs["val_macro_f1"] = float(macro_f1)
        logs["val_micro_f1"] = float(micro_f1)
        logs["val_pr_auc_macro"] = float(pr_auc_macro)
        logs["val_mean_prob"] = float(np.mean(y_prob))
        logs["val_pos_rate_tuned"] = float(np.mean(y_pred))

        fixed_metrics: list[str] = []
        for threshold in self.fixed_thresholds:
            fixed_pred = (y_prob >= threshold).astype(np.int32)
            fixed_macro = f1_score(y_true, fixed_pred, average="macro", zero_division=0)
            fixed_micro = f1_score(y_true, fixed_pred, average="micro", zero_division=0)
            suffix = str(threshold).replace(".", "")
            logs[f"val_macro_f1_t{suffix}"] = float(fixed_macro)
            logs[f"val_micro_f1_t{suffix}"] = float(fixed_micro)
            logs[f"val_pos_rate_t{suffix}"] = float(np.mean(fixed_pred))
            fixed_metrics.append(
                f"t={threshold:.1f}:macro={fixed_macro:.4f},micro={fixed_micro:.4f},pos={np.mean(fixed_pred):.4f}"
            )

        metric_value = float(logs[self.monitor])
        if metric_value > self.best_monitor:
            self.best_monitor = metric_value
            self.best_thresholds = thresholds.tolist()
            self.threshold_path.write_text(
                json.dumps(
                    {
                        "monitor": self.monitor,
                        "best_monitor": metric_value,
                        "thresholds": self.best_thresholds,
                    },
                    indent=2,
                )
            )

        log.info(
            "Epoch %d validation metrics - macro_f1=%.4f micro_f1=%.4f pr_auc_macro=%.4f mean_prob=%.4f tuned_pos_rate=%.4f",
            epoch + 1,
            macro_f1,
            micro_f1,
            pr_auc_macro,
            float(np.mean(y_prob)),
            float(np.mean(y_pred)),
        )
        log.info("Epoch %d fixed-threshold metrics - %s", epoch + 1, " | ".join(fixed_metrics))


def build_custom_cnn_multilabel(n_classes: int, crop_frames: int = SPECTROTEMP_CROP_FRAMES) -> keras.Model:
    inputs = keras.Input(shape=(96, crop_frames, 1))
    x = inputs
    for n_filters in [CNN_BASE_FILTERS, CNN_BASE_FILTERS * 2, CNN_BASE_FILTERS * 4]:
        x = layers.Conv2D(n_filters, 3, padding="same", kernel_regularizer=keras.regularizers.l2(CNN_L2))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = layers.Dropout(CNN_DROPOUT)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(CNN_DROPOUT)(x)
    outputs = layers.Dense(n_classes, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def build_transformer_multilabel(n_classes: int, crop_frames: int = SPECTROTEMP_CROP_FRAMES) -> keras.Model:
    inputs = keras.Input(shape=(96, crop_frames, 1))
    x = layers.Conv2D(64, kernel_size=(8, 8), strides=(4, 4), padding="same")(inputs)
    h = x.shape[1]
    w = x.shape[2]
    c = x.shape[3]
    x = layers.Reshape((h * w, c))(x)
    for _ in range(TRANS_DEPTH // 3):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        attn = layers.MultiHeadAttention(num_heads=TRANS_HEADS, key_dim=c, dropout=TRANS_DROPOUT)(x1, x1)
        x2 = layers.Add()([x, attn])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        mlp = layers.Dense(TRANS_MLP_DIM // 8, activation="gelu")(x3)
        mlp = layers.Dropout(TRANS_DROPOUT)(mlp)
        mlp = layers.Dense(c)(mlp)
        x = layers.Add()([x2, mlp])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(TRANS_DROPOUT)(x)
    outputs = layers.Dense(n_classes, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def build_spectrotemporal_multilabel(n_classes: int, crop_frames: int = SPECTROTEMP_CROP_FRAMES) -> keras.Model:
    inputs = keras.Input(shape=(96, crop_frames, 1))
    x = inputs

    # Convolutional frontend for local time-frequency patterns.
    for idx, n_filters in enumerate(SPECTROTEMP_FILTERS):
        stride = (2, 2) if idx < 2 else (2, 1)
        x = layers.Conv2D(n_filters, kernel_size=3, strides=stride, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Conv2D(n_filters, kernel_size=3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Dropout(SPECTROTEMP_DROPOUT)(x)

    # Collapse frequency axis but preserve time axis as a sequence.
    x = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1))(x)
    feat_dim = int(x.shape[-1])
    x = layers.Dense(feat_dim, activation="swish")(x)

    for _ in range(SPECTROTEMP_TRANSFORMER_LAYERS):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        attn = layers.MultiHeadAttention(
            num_heads=SPECTROTEMP_HEADS,
            key_dim=max(1, feat_dim // SPECTROTEMP_HEADS),
            dropout=SPECTROTEMP_DROPOUT,
        )(x1, x1)
        x2 = layers.Add()([x, attn])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        ff = layers.Dense(SPECTROTEMP_FF_DIM, activation="gelu")(x3)
        ff = layers.Dropout(SPECTROTEMP_DROPOUT)(ff)
        ff = layers.Dense(feat_dim)(ff)
        x = layers.Add()([x2, ff])

    avg_pool = layers.GlobalAveragePooling1D()(x)
    max_pool = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])
    x = layers.Dense(256, activation="swish")(x)
    x = layers.Dropout(SPECTROTEMP_DROPOUT)(x)
    outputs = layers.Dense(n_classes, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def build_musicnn_multilabel(n_classes: int, crop_frames: int = MUSICNN_CROP_FRAMES) -> keras.Model:
    inputs = keras.Input(shape=(96, crop_frames, 1))

    branches = []
    # Timbral branches: tall filters for local spectral shapes.
    for kernel in [(96, 7), (48, 7)]:
        x = layers.Conv2D(MUSICNN_BRANCH_FILTERS, kernel, padding="same", activation="relu")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=(2, 3), strides=(2, 2), padding="same")(x)
        branches.append(x)

    # Temporal branches: short frequency, longer time filters.
    for kernel in [(7, 7), (7, 15)]:
        x = layers.Conv2D(MUSICNN_BRANCH_FILTERS, kernel, padding="same", activation="relu")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=(2, 3), strides=(2, 2), padding="same")(x)
        branches.append(x)

    x = layers.Concatenate(axis=-1)(branches)

    for filters, dilation in [(96, 1), (128, 2)]:
        x = layers.Conv2D(filters, (3, 3), padding="same", dilation_rate=(1, dilation), activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(MUSICNN_DROPOUT)(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), padding="same")(x)

    x = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1))(x)
    avg_pool = layers.GlobalAveragePooling1D()(x)
    max_pool = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(MUSICNN_DROPOUT)(x)
    outputs = layers.Dense(n_classes, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def _configure_logging(log_path: Path) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for handler in list(log.handlers):
        log.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path)
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    log.setLevel(logging.INFO)


def _write_metrics(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _compile_model(model: keras.Model, learning_rate: float, weight_decay: float = 1e-4) -> None:
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=SPECTROTEMP_LABEL_SMOOTHING),
    )


def _class_pos_weights(sample_map: dict[str, list[int]], n_classes: int) -> np.ndarray:
    positives = np.zeros(n_classes, dtype=np.float64)
    for labels in sample_map.values():
        for label in labels:
            positives[label] += 1.0
    total = float(len(sample_map))
    negatives = np.maximum(total - positives, 1.0)
    positives = np.maximum(positives, 1.0)
    weights = negatives / positives
    weights = np.clip(weights, 1.0, 12.0)
    return weights.astype(np.float32)


def _make_asymmetric_multilabel_loss(pos_weights: np.ndarray, gamma_pos: float = 1.0, gamma_neg: float = 3.0, clip: float = 0.05):
    pos_weights = tf.constant(pos_weights.astype(np.float32))

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
        xs_pos = y_pred
        xs_neg = 1.0 - y_pred
        if clip and clip > 0.0:
            xs_neg = tf.clip_by_value(xs_neg + clip, 1e-6, 1.0)

        pos_loss = y_true * tf.math.log(xs_pos) * pos_weights
        neg_loss = (1.0 - y_true) * tf.math.log(xs_neg)

        pt = y_true * xs_pos + (1.0 - y_true) * xs_neg
        gamma = y_true * gamma_pos + (1.0 - y_true) * gamma_neg
        focal = tf.pow(1.0 - pt, gamma)

        loss = -(pos_loss + neg_loss) * focal
        return tf.reduce_mean(loss)

    return loss_fn


def _compile_weighted_model(model: keras.Model, learning_rate: float, weight_decay: float, pos_weights: np.ndarray) -> None:
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=1.0,
        ),
        loss=_make_asymmetric_multilabel_loss(pos_weights),
    )


def _build_datasets(splits: dict, batch_size: int, crop_frames: int = SPECTROTEMP_CROP_FRAMES) -> tuple[ExtractedMelSpecDataset, ExtractedMelSpecDataset]:
    train_gen = ExtractedMelSpecDataset(
        root_dir=MTG_AUDIOLOW_MEL_DIR,
        sample_map=splits["train"],
        n_classes=len(splits["label_names"]),
        batch_size=batch_size,
        crop_frames=crop_frames,
        mode="train",
        shuffle=True,
        channels=1,
    )
    val_gen = ExtractedMelSpecDataset(
        root_dir=MTG_AUDIOLOW_MEL_DIR,
        sample_map=splits["val"],
        n_classes=len(splits["label_names"]),
        batch_size=batch_size,
        crop_frames=crop_frames,
        mode="eval",
        shuffle=False,
        channels=1,
    )
    return train_gen, val_gen


def _select_training_artifacts(model_name: str) -> dict:
    mapping = {
        "custom": {
            "log_path": TRAIN_LOG_CNN,
            "history_path": TRAIN_HISTORY_CNN,
            "model_path": MODEL_PATH_CNN,
            "metrics_path": METRICS_TRAIN_CNN,
            "threshold_path": THRESHOLDS_PATH_CNN,
            "batch_size": BATCH_SIZE,
            "epochs": CNN_EPOCHS,
            "learning_rate": CNN_LR,
            "weight_decay": 1e-4,
        },
        "transformer": {
            "log_path": TRAIN_LOG_TRANS,
            "history_path": TRAIN_HISTORY_TRANS,
            "model_path": MODEL_PATH_TRANS,
            "metrics_path": METRICS_TRAIN_TRANS,
            "threshold_path": THRESHOLDS_PATH_TRANS,
            "batch_size": BATCH_SIZE,
            "epochs": TRANS_EPOCHS,
            "learning_rate": TRANS_LR,
            "weight_decay": 1e-4,
        },
        "musicnn": {
            "log_path": TRAIN_LOG_MUSICNN,
            "history_path": TRAIN_HISTORY_MUSICNN,
            "model_path": MODEL_PATH_MUSICNN,
            "metrics_path": METRICS_TRAIN_MUSICNN,
            "threshold_path": THRESHOLDS_PATH_MUSICNN,
            "batch_size": MUSICNN_BATCH_SIZE,
            "epochs": MUSICNN_EPOCHS,
            "learning_rate": MUSICNN_LR,
            "weight_decay": MUSICNN_WEIGHT_DECAY,
            "crop_frames": MUSICNN_CROP_FRAMES,
        },
        "spectrotemporal": {
            "log_path": TRAIN_LOG_SPECTROTEMP,
            "history_path": TRAIN_HISTORY_SPECTROTEMP,
            "model_path": MODEL_PATH_SPECTROTEMP,
            "metrics_path": METRICS_TRAIN_SPECTROTEMP,
            "threshold_path": THRESHOLDS_PATH_SPECTROTEMP,
            "batch_size": SPECTROTEMP_BATCH_SIZE,
            "epochs": SPECTROTEMP_EPOCHS,
            "learning_rate": SPECTROTEMP_LR,
            "weight_decay": SPECTROTEMP_WEIGHT_DECAY,
            "crop_frames": SPECTROTEMP_CROP_FRAMES,
        },
        "mobilenetv2": {
            "log_path": TRAIN_LOG_MNET,
            "history_path": TRAIN_HISTORY_MNET,
            "model_path": MODEL_PATH_MNET,
            "metrics_path": METRICS_TRAIN_MNET,
            "threshold_path": THRESHOLDS_PATH_MNET,
            "batch_size": BATCH_SIZE,
            "epochs": CNN_EPOCHS,
            "learning_rate": CNN_LR,
            "weight_decay": 1e-4,
            "crop_frames": SPECTROTEMP_CROP_FRAMES,
        },
    }
    return mapping[model_name]


def train(model_name: str = "spectrotemporal", splits_path: Path | None = None) -> None:
    model_name = model_name.lower().strip()
    if model_name not in {"mobilenetv2", "custom", "transformer", "spectrotemporal", "musicnn"}:
        raise ValueError("model_name must be one of: mobilenetv2, custom, transformer, spectrotemporal, musicnn")

    splits_path = Path("data/splits_jamendo.json") if splits_path is None else Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")
    if not MTG_AUDIOLOW_MEL_DIR.exists():
        raise FileNotFoundError(f"Extracted mel-spectrogram directory not found: {MTG_AUDIOLOW_MEL_DIR}")

    artifacts = _select_training_artifacts(model_name)
    _configure_logging(artifacts["log_path"])
    splits = json.loads(splits_path.read_text())
    n_classes = len(splits["label_names"])
    train_gen, val_gen = _build_datasets(
        splits,
        batch_size=artifacts["batch_size"],
        crop_frames=artifacts["crop_frames"],
    )
    pos_weights = _class_pos_weights(splits["train"], n_classes)

    log.info("Loading splits from %s", splits_path)
    log.info("Using extracted mel-spectrograms at %s", MTG_AUDIOLOW_MEL_DIR)
    log.info("Classes: %d", n_classes)
    log.info("Samples - train: %d, val: %d, test: %d", len(splits["train"]), len(splits["val"]), len(splits["test"]))
    log.info("Crop shape: (96, %d)", artifacts["crop_frames"])
    log.info(
        "Positive class weights - min: %.2f median: %.2f max: %.2f",
        float(np.min(pos_weights)),
        float(np.median(pos_weights)),
        float(np.max(pos_weights)),
    )

    if model_name == "spectrotemporal":
        model = build_spectrotemporal_multilabel(n_classes, crop_frames=artifacts["crop_frames"])
    elif model_name == "musicnn":
        model = build_musicnn_multilabel(n_classes, crop_frames=artifacts["crop_frames"])
    elif model_name == "custom":
        model = build_custom_cnn_multilabel(n_classes, crop_frames=artifacts["crop_frames"])
    elif model_name == "transformer":
        model = build_transformer_multilabel(n_classes, crop_frames=artifacts["crop_frames"])
    else:
        model = build_custom_cnn_multilabel(n_classes, crop_frames=artifacts["crop_frames"])

    model.summary(print_fn=log.info)
    _compile_weighted_model(model, artifacts["learning_rate"], artifacts["weight_decay"], pos_weights)

    validation_callback = ValidationMetricsCallback(
        val_gen=val_gen,
        threshold_path=artifacts["threshold_path"],
        monitor="val_pr_auc_macro",
    )
    if artifacts["history_path"].exists():
        artifacts["history_path"].unlink()
    callbacks = [
        validation_callback,
        keras.callbacks.ModelCheckpoint(
            filepath=str(artifacts["model_path"]),
            monitor="val_pr_auc_macro",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc_macro",
            mode="max",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc_macro",
            mode="max",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(artifacts["history_path"]), append=True),
    ]

    start = time.perf_counter()
    log.info("Training %s for %d epochs", model_name, artifacts["epochs"])
    model.fit(train_gen, validation_data=val_gen, epochs=artifacts["epochs"], callbacks=callbacks, verbose=1)

    train_seconds = round(time.perf_counter() - start, 2)
    payload = {
        "model": model_name,
        "task": "multi-label-classification",
        "train_seconds": train_seconds,
        "train_samples": len(splits["train"]),
        "val_samples": len(splits["val"]),
        "test_samples": len(splits["test"]),
        "classes": n_classes,
        "crop_shape": [96, artifacts["crop_frames"]],
        "batch_size": artifacts["batch_size"],
        "thresholds_path": str(artifacts["threshold_path"]),
        "best_val_pr_auc_macro": validation_callback.best_monitor,
    }
    _write_metrics(artifacts["metrics_path"], payload)
    log.info("Training complete. Best model saved to %s", artifacts["model_path"])
    log.info("Thresholds saved to %s", artifacts["threshold_path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multi-label genre taggers on MTG-Jamendo")
    parser.add_argument(
        "--model",
        choices=["mobilenetv2", "custom", "transformer", "spectrotemporal", "musicnn"],
        default="musicnn",
        help="Model to train",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits_jamendo.json"),
        help="Path to splits JSON file",
    )
    args = parser.parse_args()
    train(args.model, args.splits)
