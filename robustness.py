"""Test accuracy under keypoint noise (MLP, k-NN) and image corruption (CNN).

Usage:
    python robustness.py
"""
import os

import numpy as np
from matplotlib.transforms import blended_transform_factory
from PIL import Image, ImageEnhance, ImageFilter

from common import RESULTS_DIR, accuracy, class_names, load_keypoint_models, load_split, write_csv
from plotting import GRID, MUTED, SERIES, TEXT, plt
from train_cnn import NAME, load_trained_cnn, predict

NOISE_LEVELS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4] 
IMAGE_TESTS = {"blur": [0, 1, 2, 3, 4], "dark": [1.0, 0.6, 0.4, 0.25, 0.15], "lowres": [128, 64, 32, 24, 16]}
REPEATS, SEED = 5, 0
LABELS = {"mlp_keypoints": "MLP", "knn_keypoints": "k-NN"}


def run_noise(models, test):
    rows = []
    for level in NOISE_LEVELS:
        for name, model in models.items():
            accs = []
            for r in range(REPEATS):
                noise = np.random.default_rng(SEED + r).normal(0.0, level, test["kp_norm"].shape)
                accs.append(accuracy(model, test["kp_norm"] + noise.astype(np.float32), test["labels"]))
            rows.append({"experiment": "keypoint_noise", "model": name, "level": level,
                         "accuracy": np.mean(accs), "accuracy_sd": np.std(accs)})
            print(f"  noise {level:.2f}  {name:<14} {np.mean(accs):.3f}")
    return rows


def degrade(image, kind, level):
    img = Image.fromarray(image)
    size = img.size[0]
    if kind == "blur" and level > 0:
        img = img.filter(ImageFilter.GaussianBlur(level))
    elif kind == "dark":
        img = ImageEnhance.Brightness(img).enhance(level)
    elif kind == "lowres" and level < size:
        img = img.resize((level, level), Image.BILINEAR).resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def run_images(test, n_classes):
    model = load_trained_cnn(n_classes)
    rows = []
    for kind, levels in IMAGE_TESTS.items():
        for level in levels:
            images = np.stack([degrade(im, kind, level) for im in test["images"]])
            acc = float((predict(model, images, test["labels"]) == test["labels"]).mean())
            rows.append({"experiment": f"image_{kind}", "model": NAME, "level": level,
                         "accuracy": acc, "accuracy_sd": 0.0})
            print(f"  {kind:<7} {level:<5} {acc:.3f}")
    return rows


def noise_chart(rows, chance, path):
    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=150)
    for k, name in enumerate(LABELS):
        pts = [r for r in rows if r["model"] == name]
        x = [r["level"] for r in pts]
        y = np.array([r["accuracy"] for r in pts])
        sd = np.array([r["accuracy_sd"] for r in pts])
        ax.plot(x, y, color=SERIES[k], lw=2, marker="o", ms=5, label=LABELS[name], zorder=3)
        ax.fill_between(x, y - sd, y + sd, color=SERIES[k], alpha=0.15, lw=0, zorder=2)
    ax.axhline(chance, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.99, chance + 0.015, "chance", color=MUTED, fontsize=7, ha="right",
            transform=blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_xlabel("Noise added to each keypoint (fraction of hand size)", color=TEXT, fontsize=9)
    ax.set_ylabel("Test accuracy", color=TEXT, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="both", color=GRID, zorder=0)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(LABELS),
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    names = class_names()
    test = load_split("test", keys=["images", "kp_norm", "labels"])
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Keypoint noise")
    noise_rows = run_noise(load_keypoint_models(), test)
    print("Image corruption")
    rows = noise_rows + run_images(test, len(names))

    write_csv(os.path.join(RESULTS_DIR, "robustness.csv"), rows)
    noise_chart(noise_rows, 1.0 / len(names), os.path.join(RESULTS_DIR, "robustness_keypoint_noise.png"))


if __name__ == "__main__":
    main()
