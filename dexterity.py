"""Simulated reduced dexterity on the test keypoints (MLP, k-NN).

  extension: every finger shortened toward its base knuckle by factor e
  coupling: each finger (not the thumb) moved a fraction c toward the mean shape of its neighbors
  parts: coupling split into bend (along the finger) and spread (across it), plus peace/two_up merged

Calibrated k-NN rows add N changed training hands per class (and mirrors) to the k-NN, averaged over REPEATS draws.

Usage:
    python dexterity.py
    python dexterity.py --part parts
"""
import argparse
import os
from collections import Counter

import numpy as np
from sklearn.base import clone

from common import FINGERS, PALM, RESULTS_DIR, accuracy, add_mirrored, class_names, load_keypoint_models, load_split, write_csv
from plotting import SERIES, TEXT, plt

PARTS = ["extension", "coupling", "parts"]
EXTENSION_LEVELS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
NEIGHBORS = {1: [2], 2: [1, 3], 3: [2, 4], 4: [3]}  # indices into FINGERS; 0 = thumb, unchanged
EXTENSION_CALIB, COUPLING_CALIB = [10], [5, 10, 25]
MODES = ["bend + spread", "bend only", "spread only"]
MERGE = ("two_up", "peace")
TOP_ERRORS_LEVEL = 0.4
REPEATS, SEED = 5, 0
KEYS = ["kp_norm", "labels"]


def calibrated_knn(knn, base, train, change, n, rng):
    idx = []
    for c in np.unique(train["labels"]):
        idx.extend(rng.choice(np.flatnonzero(train["labels"] == c), size=n, replace=False))
    X_cal, y_cal = add_mirrored(change(train["kp_norm"][idx]), train["labels"][idx])
    return clone(knn).fit(np.concatenate([base[0], X_cal]), np.concatenate([base[1], y_cal]))


def accuracy_rows(experiment, level, models, change, test, train, base, sizes):
    X, y = change(test["kp_norm"]), test["labels"]
    rows = [{"experiment": experiment, "model": name, "level": level,
             "accuracy": accuracy(model, X, y), "accuracy_sd": 0.0} for name, model in models.items()]
    for n in sizes:
        accs = [accuracy(calibrated_knn(models["knn_keypoints"], base, train, change, n,
                                        np.random.default_rng(SEED + r)), X, y) for r in range(REPEATS)]
        rows.append({"experiment": experiment, "model": f"knn_keypoints + {n} calibration/gesture", "level": level,
                     "accuracy": float(np.mean(accs)), "accuracy_sd": float(np.std(accs))})
    print(f"  {level:.1f}  " + "  ".join(f"{r['accuracy']:.3f}" for r in rows))
    return rows


def reduce_extension(kp, factor):
    pts = kp.reshape(-1, 21, 2).copy()
    for chain in FINGERS:
        base = pts[:, chain[0]:chain[0] + 1, :]
        pts[:, chain[1:], :] = base + factor * (pts[:, chain[1:], :] - base)
    return pts.reshape(-1, 42)


def couple(kp, c):
    pts = kp.reshape(-1, 21, 2)
    out = pts.copy()
    offsets = [pts[:, chain[1:], :] - pts[:, chain[:1], :] for chain in FINGERS]
    for f, nbrs in NEIGHBORS.items():
        target = np.mean([offsets[n] for n in nbrs], axis=0)
        out[:, FINGERS[f][1:], :] = pts[:, FINGERS[f][:1], :] + (1 - c) * offsets[f] + c * target
    return out.reshape(-1, 42).astype(np.float32)


def finger_frame(pts, f):
    """Base knuckle, unit axis u (wrist to knuckle), normal v, and joint offsets along u and v."""
    chain = FINGERS[f]
    base = pts[:, chain[0], :]
    u = base - pts[:, 0, :]
    u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-8)
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    offsets = pts[:, chain[1:], :] - base[:, None, :]
    return base, u, v, (offsets * u[:, None, :]).sum(-1), (offsets * v[:, None, :]).sum(-1)


def couple_parts(kp, c, mode):
    if mode == "full (original)":
        return couple(kp, c)
    pts = kp.reshape(-1, 21, 2).astype(np.float32)
    out = pts.copy()
    frames = {f: finger_frame(pts, f) for f in range(5)}
    for f, nbrs in NEIGHBORS.items():
        base, u, v, along, side = frames[f]
        if mode != "spread only":
            along = (1 - c) * along + c * np.mean([frames[n][3] for n in nbrs], axis=0)
        if mode != "bend only":
            side = (1 - c) * side + c * np.mean([frames[n][4] for n in nbrs], axis=0)
        out[:, FINGERS[f][1:], :] = base[:, None, :] + along[..., None] * u[:, None, :] + side[..., None] * v[:, None, :]
    return out.reshape(-1, 42).astype(np.float32)


def merged_accuracy(y, pred, names):
    a, b = names.index(MERGE[0]), names.index(MERGE[1])
    return float((np.where(y == a, b, y) == np.where(pred == a, b, pred)).mean())


def top_confusions(y, pred, names, n=3):
    pairs = Counter((names[t], names[p]) for t, p in zip(y, pred) if t != p)
    return ", ".join(f"{t}->{p} ({k})" for (t, p), k in pairs.most_common(n))


def plot_hand(ax, pts):
    for chain in FINGERS + PALM:
        ax.plot(pts[chain, 0], pts[chain, 1], color=SERIES[0], lw=1.8)
    ax.plot(pts[:, 0], pts[:, 1], "o", color=SERIES[0], ms=2.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def examples_figure(test, names, c, path):
    """First test hand of each finger-count gesture: original and then each mode at coupling c."""
    gestures = [i for i, g in enumerate(names) if g not in ("like", "no_gesture")]
    picks = [int(np.flatnonzero(test["labels"] == g)[0]) for g in gestures]
    rows = [("original", test["kp_norm"][picks])] + [
        (m.replace(" ", "\n", 1), couple_parts(test["kp_norm"][picks], c, m)) for m in MODES]
    fig, axes = plt.subplots(len(rows), len(picks), figsize=(1.0 * len(picks), 1.0 * len(rows) + 0.1), dpi=150)
    for r, (label, hands) in enumerate(rows):
        for k, (ax, pts) in enumerate(zip(axes[r], hands.reshape(-1, 21, 2))):
            plot_hand(ax, pts)
            if r == 0:
                ax.set_title(names[gestures[k]], fontsize=14, color=TEXT)
            if k == 0:
                ax.set_ylabel(label, fontsize=14, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_extension(models, test, train, base):
    print("Finger extension")
    rows = []
    for e in EXTENSION_LEVELS:
        rows += accuracy_rows("finger_extension", e, models, lambda kp: reduce_extension(kp, e),
                              test, train, base, EXTENSION_CALIB)
    write_csv(os.path.join(RESULTS_DIR, "finger_extension.csv"), rows)


def run_coupling(models, test, train, base):
    print("Finger coupling")
    rows = []
    for c in LEVELS:
        rows += accuracy_rows("finger_coupling", c, models, lambda kp: couple(kp, c), test, train, base, COUPLING_CALIB)
    write_csv(os.path.join(RESULTS_DIR, "coupling.csv"), rows)


def run_parts(names, models, test):
    y, rows = test["labels"], []
    for mode in ["full (original)"] + MODES:
        print(mode)
        for c in LEVELS:
            X = couple_parts(test["kp_norm"], c, mode)
            for name, model in models.items():
                pred = model.predict(X)
                rows.append({"mode": mode, "model": name, "level": c, "accuracy": float((pred == y).mean()),
                             "accuracy_merged": merged_accuracy(y, pred, names)})
                if name == "knn_keypoints" and c == TOP_ERRORS_LEVEL:
                    top = top_confusions(y, pred, names)
            print(f"  {c:.1f}  " + "  ".join(f"{r['model']}={r['accuracy']:.3f} (merged {r['accuracy_merged']:.3f})"
                                             for r in rows[-len(models):]))
        print(f"  k-NN top errors at c={TOP_ERRORS_LEVEL}: {top}")
    write_csv(os.path.join(RESULTS_DIR, "coupling_parts.csv"), rows)
    examples_figure(test, names, 0.6, os.path.join(RESULTS_DIR, "coupling_parts_examples.png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=PARTS)
    part = p.parse_args().part
    parts = [part] if part else PARTS

    names = class_names()
    test = load_split("test", keys=KEYS)
    models = load_keypoint_models()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if parts != ["parts"]:
        train = load_split("train", keys=KEYS)
        base = add_mirrored(train["kp_norm"], train["labels"])
    for part in parts:
        if part == "extension":
            run_extension(models, test, train, base)
        elif part == "coupling":
            run_coupling(models, test, train, base)
        else:
            run_parts(names, models, test)


if __name__ == "__main__":
    main()
