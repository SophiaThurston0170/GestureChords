"""Build data: hand crops and normalized keypoints from the HaGRIDv2 sample.

Usage:
    python prepare_data.py
"""
import argparse
import io
import json
import os
import random
import time
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from common import DATA_DIR

GESTURES = ["one", "peace", "two_up", "three", "four", "palm", "fist", "like"]
REST = "no_gesture"
CLASS_NAMES = GESTURES + [REST]
SPLITS = ["train", "val", "test"]
CROP_SIZE = 128
PAD = 1.25
SEED = 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="hagridv2_10gb.zip")
    p.add_argument("--ann", default=os.path.join("annotations_v2", "annotations"))
    return p.parse_args()


def index_zip(zf):
    index = {}
    for name in zf.namelist():
        base = os.path.basename(name)
        if name.lower().endswith(".jpg") and not name.startswith("__MACOSX") and not base.startswith("._"):
            index[os.path.splitext(base)[0]] = name
    return index


def valid_landmarks(lm):
    return (isinstance(lm, list) and len(lm) == 21
            and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in lm))


def collect_hands(ann_dir, split, zip_index):
    """One record per hand in the zip with a class label, a box and 21 keypoints."""
    records = []
    for gesture in GESTURES:
        with open(os.path.join(ann_dir, split, f"{gesture}.json")) as f:
            data = json.load(f)
        for img_id, ann in data.items():
            if img_id not in zip_index:
                continue
            landmarks = ann.get("hand_landmarks") or []
            for i, (box, label) in enumerate(zip(ann.get("bboxes") or [], ann.get("labels") or [])):
                lm = landmarks[i] if i < len(landmarks) else None
                if label in CLASS_NAMES and valid_landmarks(lm) and box is not None and len(box) == 4:
                    records.append({"image_id": img_id, "label": label, "box": box,
                                    "landmarks": lm, "user_id": ann.get("user_id", "")})
        del data
    return records


def balance_rest_class(records, rng):
    """Subsample rest hands to the mean gesture class size."""
    gesture = [r for r in records if r["label"] != REST]
    rest = [r for r in records if r["label"] == REST]
    cap = int(round(np.mean(list(Counter(r["label"] for r in gesture).values()))))
    if len(rest) > cap:
        rest = rng.sample(rest, cap)
    return gesture + rest


def normalize_keypoints(lm, width, height):
    """Wrist at the origin, scaled by the wrist-to-middle-knuckle distance. Returns 42 values."""
    pts = np.asarray([p[:2] for p in lm], dtype=np.float32) * np.array([width, height], np.float32)
    pts = pts - pts[0]
    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        scale = np.abs(pts).max() + 1e-6
    return (pts / scale).reshape(-1)


def crop_hand(img, box, pad, size=CROP_SIZE):
    """Square crop centered on the box, black where it leaves the image."""
    w_img, h_img = img.size
    x, y, w, h = box
    cx, cy = (x + w / 2) * w_img, (y + h / 2) * h_img
    side = max(w * w_img, h * h_img) * pad
    x0, y0 = cx - side / 2, cy - side / 2
    crop = img.crop((int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))))
    return np.asarray(crop.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def build_split(zf, zip_index, records):
    by_image = defaultdict(list)
    for r in records:
        by_image[r["image_id"]].append(r)

    n = len(records)
    images = np.zeros((n, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    kp_norm = np.zeros((n, 42), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    image_ids, user_ids = [], []
    k, start = 0, time.time()
    for done, (img_id, hands) in enumerate(by_image.items(), 1):
        img = Image.open(io.BytesIO(zf.read(zip_index[img_id]))).convert("RGB")
        for r in hands:
            images[k] = crop_hand(img, r["box"], PAD)
            kp_norm[k] = normalize_keypoints(r["landmarks"], *img.size)
            labels[k] = CLASS_NAMES.index(r["label"])
            image_ids.append(img_id)
            user_ids.append(r["user_id"])
            k += 1
        if done % 2000 == 0:
            print(f"    {done}/{len(by_image)} images ({time.time() - start:.0f}s)")
    return {"images": images, "kp_norm": kp_norm, "labels": labels,
            "image_ids": np.array(image_ids), "user_ids": np.array(user_ids)}


def main():
    args = parse_args()
    rng = random.Random(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "classes.json"), "w") as f:
        json.dump(CLASS_NAMES, f)

    zf = zipfile.ZipFile(args.zip)
    zip_index = index_zip(zf)
    print(f"{len(zip_index)} images in {args.zip}")
    for split in SPLITS:
        records = balance_rest_class(collect_hands(args.ann, split, zip_index), rng)
        print(f"{split}: cropping {len(records)} hands")
        data = build_split(zf, zip_index, records)
        np.savez(os.path.join(DATA_DIR, f"{split}.npz"), **data)
        counts = Counter(data["labels"].tolist())
        print("  " + "  ".join(f"{name}={counts.get(i, 0)}" for i, name in enumerate(CLASS_NAMES)))


if __name__ == "__main__":
    main()
