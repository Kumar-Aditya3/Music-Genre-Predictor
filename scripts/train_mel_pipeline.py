"""
train_mel_pipeline.py - Ensemble + specialist mel-feature pipeline for broad genre tagging.

Pipeline:
- load cached mel features from train_mel_logreg.py output
- search a few top-K broad-label configurations on validation data
- train an ensemble of calibrated logistic models on the best broad label set
- train specialist family models for the broad families
- evaluate broad ensemble and hierarchical refinement on the test split
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
LOG_DIR = OUTPUTS / "logs"
LOG_PATH = LOG_DIR / "train_mel_pipeline.log"
SPLITS_PATH = ROOT / "data" / "splits_jamendo.json"
FEATURE_CACHE = OUTPUTS / "mel_feature_cache.npz"
FEATURE_KEYS = OUTPUTS / "mel_feature_cache_keys.json"

PIPELINE_METRICS = OUTPUTS / "metrics_eval_mel_pipeline.json"
PIPELINE_MODEL = OUTPUTS / "model_mel_pipeline.joblib"
PIPELINE_THRESHOLDS = OUTPUTS / "thresholds_mel_pipeline.json"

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


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def encode_labels(sample_map: dict[str, list[int]], n_classes: int) -> np.ndarray:
    y = np.zeros((len(sample_map), n_classes), dtype=np.int32)
    for row, labels in enumerate(sample_map.values()):
        y[row, labels] = 1
    return y


def select_labels(train_map: dict[str, list[int]], label_names: list[str], top_k: int) -> tuple[list[int], list[str]]:
    counts = np.zeros(len(label_names), dtype=np.int64)
    for labels in train_map.values():
        counts[labels] += 1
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


def build_xy(sample_map: dict[str, list[int]], n_classes: int, x_cache: np.ndarray, key_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    keys = list(sample_map.keys())
    x = x_cache[[key_to_idx[k] for k in keys]]
    y = encode_labels(sample_map, n_classes)
    return x, y, keys


def build_family_xy(
    sample_map: dict[str, list[int]],
    family_indices: list[int],
    x_cache: np.ndarray,
    key_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    keys = list(sample_map.keys())
    x = x_cache[[key_to_idx[k] for k in keys]]
    y = np.zeros((len(keys), len(family_indices)), dtype=np.int32)
    idx_lookup = {label: i for i, label in enumerate(family_indices)}
    for row, labels in enumerate(sample_map.values()):
        kept = [idx_lookup[label] for label in labels if label in idx_lookup]
        if kept:
            y[row, kept] = 1
    return x, y


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    thresholds = np.full(y_true.shape[1], 0.2, dtype=np.float32)
    for class_idx in range(y_true.shape[1]):
        if y_true[:, class_idx].sum() == 0:
            continue
        best_threshold = 0.2
        best_score = -1.0
        for threshold in np.arange(0.05, 0.56, 0.05):
            pred = (y_prob[:, class_idx] >= threshold).astype(np.int32)
            pos_rate = float(np.mean(pred))
            if pos_rate <= 0.0 or pos_rate >= 0.55:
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


def feature_subsets() -> dict[str, np.ndarray]:
    idx = np.arange(1157)
    static = np.r_[0:480, 864:1157]
    dynamics = np.r_[480:1157]
    chunks = np.r_[864:1157]
    return {
        "all": idx,
        "static": static,
        "dynamics": dynamics,
        "chunks": chunks,
    }


def make_ovr(c: float) -> OneVsRestClassifier:
    return OneVsRestClassifier(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        solver="liblinear",
                        max_iter=1000,
                        class_weight="balanced",
                        C=c,
                    ),
                ),
            ]
        ),
        n_jobs=-1,
    )


def predict_proba_ovr(model: OneVsRestClassifier, x: np.ndarray) -> np.ndarray:
    return np.column_stack([est.predict_proba(x)[:, 1] for est in model.estimators_])


def search_best_broad_config(splits: dict, x_cache: np.ndarray, key_to_idx: dict[str, int]) -> dict:
    candidates_topk = [30, 35, 40]
    candidates_c = [1.0, 2.0, 4.0]
    subsets = feature_subsets()
    best = None
    for top_k in candidates_topk:
        selected, names = select_labels(splits["train"], splits["label_names"], top_k)
        train_map = filter_split(splits["train"], selected)
        val_map = filter_split(splits["val"], selected)
        x_train, y_train, _ = build_xy(train_map, len(selected), x_cache, key_to_idx)
        x_val, y_val, _ = build_xy(val_map, len(selected), x_cache, key_to_idx)
        for subset_name in ("all", "static", "dynamics"):
            cols = subsets[subset_name]
            for c in candidates_c:
                log.info("Searching broad config top_k=%d subset=%s C=%.2f", top_k, subset_name, c)
                model = make_ovr(c)
                model.fit(x_train[:, cols], y_train)
                val_prob = predict_proba_ovr(model, x_val[:, cols])
                thresholds = tune_thresholds(y_val, val_prob)
                metrics = evaluate(y_val, val_prob, thresholds)
                score = (metrics["pr_auc_macro"], metrics["macro_f1"])
                log.info("Validation metrics: %s", json.dumps(metrics))
                if best is None or score > best["score"]:
                    best = {
                        "score": score,
                        "top_k": top_k,
                        "selected": selected,
                        "selected_names": names,
                        "subset_name": subset_name,
                        "cols": cols,
                        "c": c,
                        "metrics": metrics,
                    }
    assert best is not None
    return best


def family_groups(selected_names: list[str]) -> dict[str, list[str]]:
    candidates = {
        "electronic": ["dance", "downtempo", "electronic", "electropop", "house", "techno", "trance"],
        "rock_pop": ["alternative", "indie", "pop", "popfolk", "poprock", "rock"],
        "atmospheric": ["ambient", "atmospheric", "chillout", "easylistening", "lounge", "newage", "soundtrack"],
        "roots_jazz": ["classical", "folk", "funk", "jazz", "orchestral", "reggae", "world"],
    }
    selected_set = set(selected_names)
    return {
        family: [label for label in labels if label in selected_set]
        for family, labels in candidates.items()
        if len([label for label in labels if label in selected_set]) >= 3
    }


def train_specialists(
    broad_names: list[str],
    broad_train_map: dict[str, list[int]],
    broad_val_map: dict[str, list[int]],
    broad_test_map: dict[str, list[int]],
    x_cache: np.ndarray,
    key_to_idx: dict[str, int],
) -> dict:
    name_to_idx = {name: idx for idx, name in enumerate(broad_names)}
    groups = family_groups(broad_names)
    specialists = {}
    for family, labels in groups.items():
        idxs = [name_to_idx[label] for label in labels]

        x_train, y_train = build_family_xy(broad_train_map, idxs, x_cache, key_to_idx)
        x_val, y_val = build_family_xy(broad_val_map, idxs, x_cache, key_to_idx)
        if y_train.sum() < 500:
            continue
        model = make_ovr(2.0)
        model.fit(x_train, y_train)
        val_prob = predict_proba_ovr(model, x_val)
        thresholds = tune_thresholds(y_val, val_prob)
        metrics = evaluate(y_val, val_prob, thresholds)
        specialists[family] = {
            "labels": labels,
            "broad_indices": idxs,
            "model": model,
            "thresholds": thresholds,
            "val_metrics": metrics,
        }
        log.info("Specialist %s validation metrics: %s", family, json.dumps(metrics))
    return specialists


def combine_probs(base_probs: np.ndarray, specialist_probs: dict[str, np.ndarray], specialists: dict) -> np.ndarray:
    combined = base_probs.copy()
    for family, probs in specialist_probs.items():
        idxs = specialists[family]["broad_indices"]
        combined[:, idxs] = 0.45 * combined[:, idxs] + 0.55 * probs
    return combined


def main() -> None:
    configure_logging()
    splits = load_json(SPLITS_PATH)
    cache = np.load(FEATURE_CACHE)
    x_cache = cache["x"]
    cache_keys = load_json(FEATURE_KEYS)
    key_to_idx = {key: idx for idx, key in enumerate(cache_keys)}

    log.info("Searching best broad-label configuration")
    best = search_best_broad_config(splits, x_cache, key_to_idx)
    log.info("Best broad config: %s", json.dumps({k: v for k, v in best.items() if k not in {'cols', 'selected'}}, default=float))

    broad_train_map = filter_split(splits["train"], best["selected"])
    broad_val_map = filter_split(splits["val"], best["selected"])
    broad_test_map = filter_split(splits["test"], best["selected"])
    x_train, y_train, _ = build_xy(broad_train_map, len(best["selected"]), x_cache, key_to_idx)
    x_val, y_val, val_keys = build_xy(broad_val_map, len(best["selected"]), x_cache, key_to_idx)
    x_test, y_test, test_keys = build_xy(broad_test_map, len(best["selected"]), x_cache, key_to_idx)

    subsets = feature_subsets()
    ensemble_specs = [
        ("all", best["c"]),
        ("static", max(1.0, best["c"] / 2.0)),
        ("dynamics", min(4.0, best["c"] * 2.0)),
    ]
    ensemble_models = []
    val_prob_parts = []
    test_prob_parts = []
    for subset_name, c in ensemble_specs:
        cols = subsets[subset_name]
        log.info("Training ensemble member subset=%s C=%.2f", subset_name, c)
        model = make_ovr(c)
        model.fit(x_train[:, cols], y_train)
        ensemble_models.append({"subset": subset_name, "cols": cols.tolist(), "c": c, "model": model})
        val_prob_parts.append(predict_proba_ovr(model, x_val[:, cols]))
        test_prob_parts.append(predict_proba_ovr(model, x_test[:, cols]))

    val_prob = np.mean(val_prob_parts, axis=0)
    test_prob = np.mean(test_prob_parts, axis=0)
    thresholds = tune_thresholds(y_val, val_prob)
    broad_val_metrics = evaluate(y_val, val_prob, thresholds)
    broad_test_metrics = evaluate(y_test, test_prob, thresholds)
    log.info("Broad ensemble validation metrics: %s", json.dumps(broad_val_metrics))
    log.info("Broad ensemble test metrics: %s", json.dumps(broad_test_metrics))

    specialists = train_specialists(best["selected_names"], broad_train_map, broad_val_map, broad_test_map, x_cache, key_to_idx)
    specialist_val_probs = {}
    specialist_test_probs = {}
    for family, payload in specialists.items():
        x_val_sub, _ = build_family_xy(broad_val_map, payload["broad_indices"], x_cache, key_to_idx)
        x_test_sub, _ = build_family_xy(broad_test_map, payload["broad_indices"], x_cache, key_to_idx)
        specialist_val_probs[family] = predict_proba_ovr(payload["model"], x_val_sub)
        specialist_test_probs[family] = predict_proba_ovr(payload["model"], x_test_sub)

    hier_val_prob = combine_probs(val_prob, specialist_val_probs, specialists) if specialists else val_prob
    hier_test_prob = combine_probs(test_prob, specialist_test_probs, specialists) if specialists else test_prob
    hier_thresholds = tune_thresholds(y_val, hier_val_prob)
    hier_val_metrics = evaluate(y_val, hier_val_prob, hier_thresholds)
    hier_test_metrics = evaluate(y_test, hier_test_prob, hier_thresholds)
    log.info("Hierarchical validation metrics: %s", json.dumps(hier_val_metrics))
    log.info("Hierarchical test metrics: %s", json.dumps(hier_test_metrics))

    payload = {
        "best_broad_search": {
            "top_k": best["top_k"],
            "subset_name": best["subset_name"],
            "c": best["c"],
            "selected_labels": best["selected_names"],
            "validation_metrics": best["metrics"],
        },
        "broad_ensemble": {
            "members": [{"subset": member["subset"], "c": member["c"]} for member in ensemble_models],
            "val_metrics": broad_val_metrics,
            "test_metrics": broad_test_metrics,
        },
        "specialists": {
            family: {
                "labels": payload["labels"],
                "val_metrics": payload["val_metrics"],
            }
            for family, payload in specialists.items()
        },
        "hierarchical_pipeline": {
            "val_metrics": hier_val_metrics,
            "test_metrics": hier_test_metrics,
        },
    }

    joblib.dump(
        {
            "selected_labels": best["selected_names"],
            "ensemble_models": ensemble_models,
            "specialists": specialists,
            "broad_thresholds": thresholds.tolist(),
            "hier_thresholds": hier_thresholds.tolist(),
        },
        PIPELINE_MODEL,
    )
    PIPELINE_THRESHOLDS.write_text(json.dumps({"broad": thresholds.tolist(), "hier": hier_thresholds.tolist()}, indent=2))
    PIPELINE_METRICS.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
