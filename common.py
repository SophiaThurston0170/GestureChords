"""Shared paths and helpers."""
import csv
import json
import os
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from plotting import plot_confusion

DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results"
KEYPOINT_MODELS = ["mlp_keypoints", "knn_keypoints"]

# MediaPipe keypoint indices (0 = wrist). Each finger runs from its base knuckle to its tip.
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
PALM = [[0, 1], [0, 5], [0, 17], [5, 9], [9, 13], [13, 17]]


def load_split(split, keys=None):
    with np.load(os.path.join(DATA_DIR, f"{split}.npz")) as d:
        return {k: d[k] for k in (keys or d.files)}


def class_names():
    with open(os.path.join(DATA_DIR, "classes.json")) as f:
        return json.load(f)


def add_mirrored(X, y):
    """Append left-right flipped copies of normalized keypoints."""
    flipped = X.reshape(-1, 21, 2) * np.float32([-1, 1])
    return np.concatenate([X, flipped.reshape(-1, 42)]), np.concatenate([y, y])


def load_keypoint_models():
    return {m: joblib.load(os.path.join(MODELS_DIR, f"{m}.joblib")) for m in KEYPOINT_MODELS}


def accuracy(model, X, y):
    return float((model.predict(X) == y).mean())


def ms_per_call(fn, inputs, warmup=10):
    """Mean time per call, one hand at a time."""
    for x in inputs[:warmup]:
        fn(x)
    start = time.perf_counter()
    for x in inputs:
        fn(x)
    return (time.perf_counter() - start) / len(inputs) * 1000


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def save_results(name, y_true, y_pred, names, extra):
    """Save the report, predictions and confusion matrix, and add the model to metrics.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    labels = list(range(len(names)))
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels, target_names=names, digits=3, zero_division=0)
    print(f"\n=== {name} ===  n={len(y_true)}  accuracy={acc:.3f}  macro-F1={f1:.3f}\n{report}")

    with open(os.path.join(RESULTS_DIR, f"{name}_report.txt"), "w") as f:
        f.write(f"{name}\nn={len(y_true)}\naccuracy={acc:.4f}\nmacro_f1={f1:.4f}\n\n{report}")
    np.savez(os.path.join(RESULTS_DIR, f"{name}_preds.npz"), y_true=np.asarray(y_true), y_pred=np.asarray(y_pred))
    plot_confusion(confusion_matrix(y_true, y_pred, labels=labels), names,
                   f"Confusion matrix: {name} (n={len(y_true)})", os.path.join(RESULTS_DIR, f"{name}_confusion.png"))

    path = os.path.join(RESULTS_DIR, "metrics.json")
    metrics = {}
    if os.path.exists(path):
        with open(path) as f:
            metrics = json.load(f)
    metrics[name] = {"n": int(len(y_true)), "accuracy": float(acc), "macro_f1": float(f1), **extra}
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
