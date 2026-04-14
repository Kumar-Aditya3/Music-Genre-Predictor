"""
app.py - Flask web server: serves the UI and exposes the /predict endpoint.

Run independently (models must exist in outputs/):
    python app/app.py
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from flask import Flask, jsonify, render_template, request
from scipy.ndimage import zoom

sys.path.append(str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    FLASK_HOST,
    FLASK_PORT,
    MODEL_PATH_PANNS_CLASSIFIER,
    HOP_LENGTH,
    IMG_SIZE,
    MAX_UPLOAD_MB,
    MODEL_PATH_CNN,
    MODEL_PATH_MNET,
    MODEL_PATH_TRANS,
    MODEL_PATH_YAMNET,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SPLITS_FILE,
    THRESHOLDS_PATH_PANNS_CLASSIFIER,
    YAMNET_HANDLE,
    YAMNET_SAMPLE_RATE,
    YAMNET_SEG_SECONDS,
    YAMNET_SEG_HOP,
)
from scripts.config import PANNS_CHUNK_HOP_SECONDS, PANNS_CHUNK_SECONDS, PANNS_SAMPLE_RATE

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {"mp3", "wav", "ogg", "flac"}

# Globals - loaded once at startup
_models: dict[str, tf.keras.Model] = {}
_label_map: dict[int, str] = {}
_yamnet_model: object | None = None
_panns_classifier: object | None = None
_panns_thresholds: np.ndarray | None = None
_panns_labels: list[str] = []
_panns_embedder: object | None = None


def _load_models() -> None:
    """Load trained models and genre label map into module globals."""
    global _models, _label_map, _panns_classifier, _panns_thresholds, _panns_labels

    model_paths = {
        "mobilenetv2": MODEL_PATH_MNET,
        "custom": MODEL_PATH_CNN,
        "transformer": MODEL_PATH_TRANS,
        "yamnet": MODEL_PATH_YAMNET,
    }
    _models = {}
    for name, path in model_paths.items():
        if not path.exists():
            log.warning(f"Model not found at {path} - skipping {name}.")
            continue
        try:
            log.info(f"Loading model '{name}' from {path}...")
            _models[name] = tf.keras.models.load_model(path)
            log.info(f"Model '{name}' loaded.")
        except Exception as exc:
            log.warning("Failed to load model '%s' from %s - skipping it. %s", name, path, exc)

    if MODEL_PATH_PANNS_CLASSIFIER.exists() and THRESHOLDS_PATH_PANNS_CLASSIFIER.exists():
        log.info("Loading model 'panns' from %s...", MODEL_PATH_PANNS_CLASSIFIER)
        payload = joblib.load(MODEL_PATH_PANNS_CLASSIFIER)
        thresholds_payload = json.loads(THRESHOLDS_PATH_PANNS_CLASSIFIER.read_text())
        _panns_classifier = payload
        _panns_labels = payload["selected_labels"]
        _panns_thresholds = np.asarray(thresholds_payload["thresholds"], dtype=np.float32)
        _models["panns"] = _panns_classifier
        log.info("Model 'panns' loaded.")

    if not _models:
        raise FileNotFoundError("No models found. Train a model before running the app.")

    if SPLITS_FILE.exists():
        splits = json.loads(SPLITS_FILE.read_text())
        lm: dict[str, int] = splits["label_map"]
        _label_map = {v: k for k, v in lm.items()}
    else:
        log.warning("splits.json not found - genre names will fall back to indices.")


def _load_yamnet() -> object:
    global _yamnet_model
    if _yamnet_model is None:
        log.info(f"Loading YAMNet from {YAMNET_HANDLE}...")
        _yamnet_model = hub.load(YAMNET_HANDLE)
    return _yamnet_model


def _load_panns_embedder() -> object:
    global _panns_embedder
    if _panns_embedder is None:
        from scripts.extract_embeddings_panns_rolling import ensure_panns_assets

        ensure_panns_assets()
        from panns_inference import AudioTagging

        checkpoint_path = Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
        log.info("Loading PANNs embedder from %s...", checkpoint_path)
        _panns_embedder = AudioTagging(checkpoint_path=checkpoint_path, device="cpu")
    return _panns_embedder


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _audio_to_spectrogram(audio_bytes: bytes) -> np.ndarray:
    """Convert raw audio bytes -> (1, IMG_SIZE, IMG_SIZE, 3) tensor."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True, duration=30.0)
    Path(tmp_path).unlink(missing_ok=True)

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mean, std = mel_db.mean(), mel_db.std() + 1e-8
    mel_db = (mel_db - mean) / std

    sy = IMG_SIZE / mel_db.shape[0]
    sx = IMG_SIZE / mel_db.shape[1]
    mel_resized = zoom(mel_db, (sy, sx)).astype(np.float32)

    # -> (224, 224, 3) -> (1, 224, 224, 3)
    tensor = np.stack([mel_resized, mel_resized, mel_resized], axis=-1)
    return np.expand_dims(tensor, axis=0)


def _audio_to_yamnet_embedding(audio_bytes: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    y, sr = librosa.load(tmp_path, sr=YAMNET_SAMPLE_RATE, mono=True, duration=30.0)
    Path(tmp_path).unlink(missing_ok=True)

    yamnet = _load_yamnet()
    seg_len = int(YAMNET_SEG_SECONDS * YAMNET_SAMPLE_RATE)
    hop = int(YAMNET_SEG_HOP * YAMNET_SAMPLE_RATE)
    segments = []
    for start in range(0, max(1, len(y) - seg_len + 1), hop):
        seg = y[start : start + seg_len]
        if len(seg) < seg_len:
            break
        segments.append(seg)
    if not segments:
        segments = [y[:seg_len]]
    seg_embs = []
    for seg in segments:
        scores, embeddings, spectrogram = yamnet(seg)
        seg_embs.append(tf.reduce_mean(embeddings, axis=0))
    emb = tf.reduce_mean(tf.stack(seg_embs, axis=0), axis=0).numpy().astype(np.float32)
    return np.expand_dims(emb, axis=0)


def _audio_to_panns_embedding(audio_bytes: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    y, sr = librosa.load(tmp_path, sr=PANNS_SAMPLE_RATE, mono=True, duration=30.0)
    Path(tmp_path).unlink(missing_ok=True)

    seg_len = int(PANNS_CHUNK_SECONDS * PANNS_SAMPLE_RATE)
    hop = int(PANNS_CHUNK_HOP_SECONDS * PANNS_SAMPLE_RATE)
    if len(y) == 0:
        raise ValueError("Could not decode audio into waveform.")

    segments = []
    if len(y) <= seg_len:
        padded = np.pad(y, (0, max(0, seg_len - len(y))), mode="constant")
        segments = [padded.astype(np.float32)]
    else:
        for start in range(0, len(y) - seg_len + 1, hop):
            segments.append(y[start : start + seg_len].astype(np.float32))
        tail = y[-seg_len:].astype(np.float32)
        if not segments or not np.array_equal(segments[-1], tail):
            segments.append(tail)

    embedder = _load_panns_embedder()
    embeddings = []
    for seg in segments:
        _, embedding = embedder.inference(seg[None, :])
        embeddings.append(np.asarray(embedding[0], dtype=np.float32))
    emb = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
    return np.expand_dims(emb, axis=0)


def _predict_panns_probabilities(x: np.ndarray) -> np.ndarray:
    if _panns_classifier is None:
        raise RuntimeError("PANNs classifier artifacts are not available yet.")
    artifact_type = _panns_classifier.get("artifact_type", "single")
    if artifact_type == "ensemble":
        member_probs = []
        for member in _panns_classifier["members"]:
            model = member["model"]
            if hasattr(model, "estimators_"):
                probs = np.column_stack([est.predict_proba(x)[:, 1] for est in model.estimators_])[0]
            else:
                raw = model.predict_proba(x)
                if isinstance(raw, list):
                    probs = np.column_stack([np.asarray(p)[:, 1] for p in raw])[0]
                else:
                    probs = np.asarray(raw)[0]
            member_probs.append(probs)
        probs = np.mean(np.stack(member_probs, axis=0), axis=0)
    else:
        model = _panns_classifier["model"]
        if hasattr(model, "estimators_"):
            probs = np.column_stack([est.predict_proba(x)[:, 1] for est in model.estimators_])[0]
        else:
            raw = model.predict_proba(x)
            if isinstance(raw, list):
                probs = np.column_stack([np.asarray(p)[:, 1] for p in raw])[0]
            else:
                probs = np.asarray(raw)[0]

    calibrators = _panns_classifier.get("calibrators", [])
    if calibrators:
        calibrated = np.empty_like(probs, dtype=np.float32)
        for idx, calibrator in enumerate(calibrators):
            if calibrator.get("kind") == "isotonic":
                calibrated[idx] = float(calibrator["model"].transform([float(probs[idx])])[0])
            else:
                calibrated[idx] = float(probs[idx])
        probs = calibrated
    return probs


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    model_name = request.form.get("model", "").strip().lower()
    if not model_name:
        return jsonify({"error": "Model selection required."}), 400
    if model_name not in _models:
        available = ", ".join(sorted(_models.keys()))
        return jsonify({"error": f"Model '{model_name}' not available. Available: {available}"}), 400

    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided."}), 400

    file = request.files["audio"]
    if file.filename == "" or not _allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use MP3, WAV, OGG, or FLAC."}), 400

    try:
        audio_bytes = file.read()
        if model_name == "yamnet":
            tensor = _audio_to_yamnet_embedding(audio_bytes)
        elif model_name == "panns":
            tensor = _audio_to_panns_embedding(audio_bytes)
        else:
            tensor = _audio_to_spectrogram(audio_bytes)
        if model_name == "panns":
            if _panns_classifier is None or _panns_thresholds is None:
                raise RuntimeError("PANNs classifier artifacts are not available yet.")
            probs = _predict_panns_probabilities(tensor)
            labels = _panns_labels
            thresholds = _panns_thresholds
            ranked = sorted(zip(labels, probs, thresholds), key=lambda item: item[1], reverse=True)
            probabilities = {label: float(round(float(prob), 4)) for label, prob, _ in ranked}
            positive = [(label, prob) for label, prob, thr in ranked if prob >= float(thr)]
            top_genre, confidence = positive[0] if positive else (ranked[0][0], ranked[0][1])
        else:
            probs = _models[model_name].predict(tensor, verbose=0)[0]  # (n_classes,)
            probabilities = {
                _label_map.get(i, str(i)): float(round(float(p), 4))
                for i, p in enumerate(probs)
            }
            top_idx = int(np.argmax(probs))
            top_genre = _label_map.get(top_idx, str(top_idx))
            confidence = float(round(float(probs[top_idx]), 4))

        return jsonify({
            "model": model_name,
            "top_genre": top_genre,
            "confidence": float(round(float(confidence), 4)),
            "probabilities": probabilities,
        })

    except Exception as exc:
        log.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _load_models()
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)
