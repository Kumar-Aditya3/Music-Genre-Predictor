"""
Train a lightweight multi-label classifier on pretrained PANNs embeddings.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score
from sklearn.multioutput import ClassifierChain
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    LOG_DIR,
    METRICS_EVAL_PANNS_CLASSIFIER,
    MODEL_PATH_PANNS_CLASSIFIER,
    PANNS_CLASSIFIER_KIND,
    PANNS_EMBED_DIR,
    PANNS_ENSEMBLE_LOGREG_C,
    PANNS_ENSEMBLE_MLP_SMALL,
    PANNS_ENSEMBLE_MLP_TINY,
    PANNS_ENSEMBLE_PCA_COMPONENTS,
    PANNS_MLP_ALPHA,
    PANNS_MLP_HIDDEN,
    PANNS_MLP_MAX_ITER,
    PANNS_MLP_SEED,
    PANNS_TOP_K,
    SPLITS_FILE_JAMENDO,
    THRESHOLDS_PATH_PANNS_CLASSIFIER,
    TRAIN_LOG_PANNS_CLASSIFIER,
)


log = logging.getLogger(__name__)


def configure_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in list(log.handlers):
        log.removeHandler(handler)
    file_handler = logging.FileHandler(TRAIN_LOG_PANNS_CLASSIFIER)
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    log.setLevel(logging.INFO)


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text())


def select_top_labels(
    train_map: dict[str, list[int]], label_names: list[str], top_k: int
) -> tuple[list[int], list[str]]:
    counts = np.zeros(len(label_names), dtype=np.int64)
    for labels in train_map.values():
        counts[labels] += 1
    selected = sorted(int(i) for i in np.argsort(counts)[-top_k:])
    return selected, [label_names[i] for i in selected]


def filter_split(sample_map: dict[str, list[int]], selected: list[int]) -> dict[str, list[int]]:
    selected_set = set(selected)
    reindex = {old: new for new, old in enumerate(selected)}
    filtered = {}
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


def embedding_path(track_id: str) -> Path:
    return PANNS_EMBED_DIR / track_id[-2:] / f"{track_id}.npy"


def filter_available(sample_map: dict[str, list[int]]) -> dict[str, list[int]]:
    return {k: v for k, v in sample_map.items() if embedding_path(k).exists()}


def build_xy(sample_map: dict[str, list[int]], n_classes: int, allow_partial: bool = False) -> tuple[np.ndarray, np.ndarray]:
    keys = list(sample_map.keys())
    missing = [k for k in keys if not embedding_path(k).exists()]
    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Missing PANNs embeddings for {len(missing)} tracks; first missing: {missing[0]}"
        )
    if allow_partial:
        keys = [k for k in keys if embedding_path(k).exists()]
        sample_map = {k: sample_map[k] for k in keys}
    x = np.asarray([np.load(embedding_path(k)).astype(np.float32) for k in keys], dtype=np.float32)
    y = encode_labels(sample_map, n_classes)
    return x, y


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
        "label_accuracy": float(np.mean(y_true == y_pred)),
        "exact_match_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
    }


def predict_probabilities(model, x: np.ndarray) -> np.ndarray:
    if isinstance(model, OneVsRestClassifier):
        return np.column_stack([est.predict_proba(x)[:, 1] for est in model.estimators_])
    if isinstance(model, ClassifierChain):
        probs = model.predict_proba(x)
        if isinstance(probs, list):
            return np.column_stack([np.asarray(p)[:, 1] for p in probs])
        probs = np.asarray(probs)
        if probs.ndim == 2:
            return probs
    raise TypeError(f"Unsupported model type for probability prediction: {type(model)!r}")


def build_estimator(kind: str, c: float, seed: int = 42, hidden: tuple[int, ...] | None = None) -> OneVsRestClassifier:
    if kind == "logreg":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced", C=c)),
            ]
        )
    elif kind == "pca_logreg":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=PANNS_ENSEMBLE_PCA_COMPONENTS, random_state=seed)),
                ("clf", LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced", C=c)),
            ]
        )
    elif kind == "mlp":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=hidden or PANNS_MLP_HIDDEN,
                        activation="relu",
                        alpha=PANNS_MLP_ALPHA,
                        learning_rate_init=1e-3,
                        early_stopping=True,
                        validation_fraction=0.1,
                        max_iter=PANNS_MLP_MAX_ITER,
                        random_state=seed,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unsupported classifier kind: {kind}")
    return OneVsRestClassifier(base, n_jobs=-1)


def build_ensemble_specs() -> list[dict]:
    return [
        {"name": "mlp_big_seed42", "kind": "mlp", "seed": 42, "hidden": PANNS_MLP_HIDDEN},
        {"name": "mlp_big_seed7", "kind": "mlp", "seed": 7, "hidden": PANNS_MLP_HIDDEN},
        {"name": "mlp_big_seed99", "kind": "mlp", "seed": 99, "hidden": PANNS_MLP_HIDDEN},
        {"name": "mlp_small_seed42", "kind": "mlp", "seed": 42, "hidden": PANNS_ENSEMBLE_MLP_SMALL},
        {"name": "mlp_tiny_seed42", "kind": "mlp", "seed": 42, "hidden": PANNS_ENSEMBLE_MLP_TINY},
        {"name": "logreg_c1", "kind": "logreg", "seed": 42, "c": PANNS_ENSEMBLE_LOGREG_C},
        {"name": "pca256_logreg", "kind": "pca_logreg", "seed": 42, "c": PANNS_ENSEMBLE_LOGREG_C},
        {"name": "chain_logreg", "kind": "chain_logreg", "seed": 42, "c": PANNS_ENSEMBLE_LOGREG_C},
    ]


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    thresholds = np.full(y_true.shape[1], 0.25, dtype=np.float32)
    grid = np.arange(0.05, 0.86, 0.05)
    for class_idx in range(y_true.shape[1]):
        yt = y_true[:, class_idx]
        if yt.sum() == 0:
            continue
        candidates = []
        for threshold in grid:
            pred = (y_prob[:, class_idx] >= threshold).astype(np.int32)
            pos_rate = float(np.mean(pred))
            if pos_rate <= 0.0 or pos_rate >= 0.45:
                continue
            f1 = f1_score(yt, pred, zero_division=0)
            precision = precision_score(yt, pred, zero_division=0)
            score = f1 + 0.08 * precision
            candidates.append((score, precision, f1, float(threshold)))
        if not candidates:
            continue
        precise = [c for c in candidates if c[1] >= 0.35]
        best = max(precise or candidates, key=lambda item: (item[0], item[1], item[2]))
        thresholds[class_idx] = best[3]
    return thresholds


def fit_calibrators(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    calibrators: list[dict] = []
    for class_idx in range(y_true.shape[1]):
        yt = y_true[:, class_idx]
        yp = y_prob[:, class_idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            calibrators.append({"kind": "identity"})
            continue
        try:
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(yp, yt)
            calibrators.append({"kind": "isotonic", "model": model})
        except Exception:
            calibrators.append({"kind": "identity"})
    return calibrators


def apply_calibrators(y_prob: np.ndarray, calibrators: list[dict]) -> np.ndarray:
    out = np.empty_like(y_prob, dtype=np.float32)
    for class_idx, calibrator in enumerate(calibrators):
        if calibrator["kind"] == "isotonic":
            out[:, class_idx] = calibrator["model"].transform(y_prob[:, class_idx]).astype(np.float32)
        else:
            out[:, class_idx] = y_prob[:, class_idx].astype(np.float32)
    return out


def fit_single_model(
    spec: dict, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray]:
    if spec["kind"] == "chain_logreg":
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced", C=spec.get("c", 1.0))),
            ]
        )
        estimator = ClassifierChain(base, order="random", random_state=spec.get("seed", 42))
    else:
        estimator = build_estimator(
            spec["kind"],
            spec.get("c", 1.0),
            seed=spec.get("seed", 42),
            hidden=spec.get("hidden"),
        )
    log.info("Fitting ensemble member %s", spec["name"])
    estimator.fit(x_train, y_train)
    val_prob = predict_probabilities(estimator, x_val)
    test_prob = predict_probabilities(estimator, x_test)
    return (
        {
            "name": spec["name"],
            "kind": spec["kind"],
            "seed": spec.get("seed"),
            "c": spec.get("c"),
            "hidden": list(spec["hidden"]) if isinstance(spec.get("hidden"), tuple) else spec.get("hidden"),
            "model": estimator,
        },
        val_prob,
        test_prob,
    )


def save_artifacts(payload: dict, artifact: dict, thresholds: np.ndarray) -> None:
    joblib.dump(artifact, MODEL_PATH_PANNS_CLASSIFIER)
    THRESHOLDS_PATH_PANNS_CLASSIFIER.write_text(
        json.dumps({"thresholds": thresholds.tolist(), "labels": artifact["selected_labels"]}, indent=2)
    )
    METRICS_EVAL_PANNS_CLASSIFIER.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train top-K broad genre classifier on PANNs embeddings")
    parser.add_argument("--splits", type=Path, default=SPLITS_FILE_JAMENDO)
    parser.add_argument("--top-k", type=int, default=PANNS_TOP_K)
    parser.add_argument("--classifier", choices=["mlp", "logreg", "ensemble"], default=PANNS_CLASSIFIER_KIND)
    parser.add_argument("--c", type=float, default=PANNS_ENSEMBLE_LOGREG_C, help="Used for logistic models.")
    parser.add_argument("--allow-partial", action="store_true", help="Train on currently available embeddings only.")
    args = parser.parse_args()

    configure_logging()
    splits = load_splits(args.splits)
    selected, selected_names = select_top_labels(splits["train"], splits["label_names"], args.top_k)
    train_map = filter_split(splits["train"], selected)
    val_map = filter_split(splits["val"], selected)
    test_map = filter_split(splits["test"], selected)
    if args.allow_partial:
        train_map = filter_available(train_map)
        val_map = filter_available(val_map)
        test_map = filter_available(test_map)

    log.info("Training PANNs classifier kind=%s for %d labels", args.classifier, len(selected_names))
    x_train, y_train = build_xy(train_map, len(selected), allow_partial=args.allow_partial)
    x_val, y_val = build_xy(val_map, len(selected), allow_partial=args.allow_partial)
    x_test, y_test = build_xy(test_map, len(selected), allow_partial=args.allow_partial)

    if args.classifier == "ensemble":
        members = []
        val_probs = []
        test_probs = []
        for spec in build_ensemble_specs():
            member, val_prob, test_prob = fit_single_model(spec, x_train, y_train, x_val, x_test)
            members.append(member)
            val_probs.append(val_prob)
            test_probs.append(test_prob)
        val_prob = np.mean(np.stack(val_probs, axis=0), axis=0)
        test_prob = np.mean(np.stack(test_probs, axis=0), axis=0)
        artifact = {
            "artifact_type": "ensemble",
            "members": members,
            "selected_labels": selected_names,
            "classifier": "ensemble",
        }
    else:
        spec = {
            "name": args.classifier,
            "kind": args.classifier,
            "seed": PANNS_MLP_SEED,
            "c": args.c,
            "hidden": PANNS_MLP_HIDDEN if args.classifier == "mlp" else None,
        }
        member, val_prob, test_prob = fit_single_model(spec, x_train, y_train, x_val, x_test)
        artifact = {
            "artifact_type": "single",
            "model": member["model"],
            "selected_labels": selected_names,
            "classifier": args.classifier,
        }

    calibrators = fit_calibrators(y_val, val_prob)
    val_prob = apply_calibrators(val_prob, calibrators)
    test_prob = apply_calibrators(test_prob, calibrators)

    thresholds = tune_thresholds(y_val, val_prob)
    val_metrics = evaluate(y_val, val_prob, thresholds)
    test_metrics = evaluate(y_test, test_prob, thresholds)
    log.info("Validation metrics: %s", json.dumps(val_metrics))
    log.info("Test metrics: %s", json.dumps(test_metrics))

    artifact["calibrators"] = calibrators

    payload = {
        "model": "panns_classifier",
        "classifier": args.classifier,
        "top_k": args.top_k,
        "artifact_mode": "partial_snapshot" if args.allow_partial else "full",
        "selected_labels": selected_names,
        "train_samples": int(len(train_map)),
        "val_samples": int(len(val_map)),
        "test_samples": int(len(test_map)),
        "embedding_dim": int(x_train.shape[1]),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    if args.classifier == "ensemble":
        payload["members"] = [
            {
                "name": member["name"],
                "kind": member["kind"],
                "seed": member.get("seed"),
                "c": member.get("c"),
                "hidden": member.get("hidden"),
            }
            for member in artifact["members"]
        ]

    save_artifacts(payload, artifact, thresholds)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
