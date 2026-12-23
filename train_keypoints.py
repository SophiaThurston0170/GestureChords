"""Train the MLP and k-NN on normalized keypoints.

Usage:
    python train_keypoints.py
"""
import os
import time

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import MODELS_DIR, accuracy, add_mirrored, class_names, load_split, ms_per_call, save_results

KEYS = ["kp_norm", "labels"]
SEED = 0


def main():
    names = class_names()
    train, val, test = (load_split(s, keys=KEYS) for s in ["train", "val", "test"])
    X_train, y_train = add_mirrored(train["kp_norm"], train["labels"])
    print(f"Training on {len(X_train)} keypoint sets")

    models = {
        "mlp_keypoints": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=15, random_state=SEED)),
        "knn_keypoints": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
    }

    os.makedirs(MODELS_DIR, exist_ok=True)
    samples = test["kp_norm"][np.random.default_rng(SEED).integers(0, len(test["kp_norm"]), 200), None, :]
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        train_s = time.time() - start
        val_acc = accuracy(model, val["kp_norm"], val["labels"])
        latency = ms_per_call(model.predict, samples)
        print(f"\n{name}: trained in {train_s:.1f}s, validation accuracy {val_acc:.3f}, {latency:.2f} ms per hand")
        joblib.dump(model, os.path.join(MODELS_DIR, f"{name}.joblib"))
        save_results(name, test["labels"], model.predict(test["kp_norm"]), names,
                     {"val_accuracy": val_acc, "train_seconds": train_s, "ms_per_hand": latency})


if __name__ == "__main__":
    main()
