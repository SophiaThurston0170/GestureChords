"""Summarize all models on the test set: results/summary.csv with 95% bootstrap intervals,
and results/<model>_mistakes.png with the misclassified test hands.

Usage:
    python compare.py
"""
import json
import os

import numpy as np

from common import RESULTS_DIR, class_names, load_split, write_csv
from plotting import TEXT, plt


def bootstrap_ci(y_true, y_pred, n_labels, reps=1000, seed=0):
    """95% intervals for accuracy and macro-F1, scored from each resample's confusion matrix."""
    i = np.random.default_rng(seed).integers(0, len(y_true), (reps, len(y_true)))
    t, p = y_true[i], y_pred[i]
    accs = (t == p).mean(axis=1)
    cm = np.zeros((reps, n_labels, n_labels))
    np.add.at(cm, (np.arange(reps)[:, None], t, p), 1)
    tp = cm[:, np.arange(n_labels), np.arange(n_labels)]
    denom = cm.sum(axis=1) + cm.sum(axis=2)  # (tp + fp) + (tp + fn)
    f1s = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean(axis=1)
    return np.percentile(accs, [2.5, 97.5]), np.percentile(f1s, [2.5, 97.5])


def mistakes_grid(name, test, y_pred, names, path, cols=6):
    wrong = np.flatnonzero(test["labels"] != y_pred)
    if len(wrong) == 0:
        return
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 2.2 + 0.4), dpi=120, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(test["images"][i])
        ax.set_title(f"true: {names[test['labels'][i]]}\npred: {names[y_pred[i]]}", fontsize=7, color=TEXT)
    fig.suptitle(f"{name}: {len(wrong)} of {len(y_pred)} test hands misclassified", fontsize=9, color=TEXT)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    names = class_names()
    with open(os.path.join(RESULTS_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    test = load_split("test", keys=["images", "labels"])

    rows = []
    for m in sorted(metrics):
        y_pred = np.load(os.path.join(RESULTS_DIR, f"{m}_preds.npz"))["y_pred"]
        (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(test["labels"], y_pred, len(names))
        r = metrics[m]
        rows.append({"model": m, "n_test": r["n"],
                     "accuracy": round(r["accuracy"], 3), "accuracy_95ci": f"{a_lo:.3f}-{a_hi:.3f}",
                     "macro_f1": round(r["macro_f1"], 3), "macro_f1_95ci": f"{f_lo:.3f}-{f_hi:.3f}",
                     "val_accuracy": round(r["val_accuracy"], 3), "ms_per_hand": round(r["ms_per_hand"], 2)})
        print(f"{m:<24}{r['accuracy']:.3f} ({rows[-1]['accuracy_95ci']})  "
              f"F1 {r['macro_f1']:.3f} ({rows[-1]['macro_f1_95ci']})  {r['ms_per_hand']:.2f} ms")
        mistakes_grid(m, test, y_pred, names, os.path.join(RESULTS_DIR, f"{m}_mistakes.png"))
    write_csv(os.path.join(RESULTS_DIR, "summary.csv"), rows)


if __name__ == "__main__":
    main()
