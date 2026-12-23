"""Live webcam prototype with an accuracy test.

Keys: 1-9 set the gesture being made (scored after SETTLE seconds), 0 stops scoring, q or Esc quits.
Each session saves a per-frame log, a summary and the tracked keypoints in results/.

Usage:
    python live.py                 # k-NN
    python live.py --model mlp
    python live.py --model cnn
"""
import argparse
import csv
import os
import time
import urllib.request
from collections import Counter, defaultdict

import cv2
import joblib
import numpy as np
from PIL import Image

from chords import CHORDS, ChordPlayer
from common import FINGERS, MODELS_DIR, PALM, RESULTS_DIR, class_names
from prepare_data import crop_hand, normalize_keypoints

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_MODEL_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")
CONNECTIONS = PALM + [[a, b] for f in FINGERS for a, b in zip(f, f[1:])]
SETTLE = 1.0
CNN_PAD = 1.4 
GREEN, RED, WHITE, GRAY, GOLD = (80, 200, 80), (60, 60, 230), (255, 255, 255), (170, 170, 170), (60, 200, 250)


class HandTracker:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not os.path.exists(HAND_MODEL_PATH):
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        self.mp = mp
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_hands=1))
        self.last_ts = -1

    def find(self, rgb):
        self.last_ts = max(int(time.monotonic() * 1000), self.last_ts + 1) 
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        hands = self.landmarker.detect_for_video(image, self.last_ts).hand_landmarks
        return np.array([[p.x, p.y] for p in hands[0]], dtype=np.float32) if hands else None

    def close(self):
        self.landmarker.close()


class KeypointClassifier:
    def __init__(self, name):
        self.model = joblib.load(os.path.join(MODELS_DIR, f"{name}_keypoints.joblib"))

    def classify(self, landmarks, rgb):
        h, w = rgb.shape[:2]
        proba = self.model.predict_proba(normalize_keypoints(landmarks.tolist(), w, h)[None, :])[0]
        return int(np.argmax(proba)), float(proba.max())


class CNNClassifier:
    def __init__(self, n_classes):
        import torch

        from train_cnn import NORMALIZE, load_trained_cnn, to_tensor
        self.torch, self.normalize, self.to_tensor = torch, NORMALIZE, to_tensor
        self.model = load_trained_cnn(n_classes)

    def classify(self, landmarks, rgb):
        lo, hi = landmarks.min(0), landmarks.max(0)
        box = [float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]
        x = self.normalize(self.to_tensor(crop_hand(Image.fromarray(rgb), box, CNN_PAD)))
        with self.torch.no_grad():
            proba = self.torch.softmax(self.model(x[None]), dim=1)[0].numpy()
        return int(np.argmax(proba)), float(proba.max())


class Scorer:
    def __init__(self, names):
        self.names = names
        self.target, self.start = None, 0.0
        self.counts = defaultdict(Counter) 

    def set_target(self, index):
        self.target, self.start = index, time.monotonic()

    def active(self):
        return self.target is not None and time.monotonic() - self.start >= SETTLE

    def add(self, pred):
        if self.active():
            self.counts[self.target][pred if pred is not None else "no hand"] += 1

    def accuracy(self, target=None):
        targets = [target] if target is not None else list(self.counts)
        right = sum(self.counts[t][t] for t in targets)
        scored = sum(n for t in targets for k, n in self.counts[t].items() if k != "no hand")
        return (right / scored if scored else None), scored

    def report(self):
        lines = [f"{'gesture':<12}{'frames':>8}{'accuracy':>10}{'no hand':>9}  most common error"]
        for t in sorted(self.counts):
            acc, scored = self.accuracy(t)
            errors = Counter({k: n for k, n in self.counts[t].items() if k not in (t, "no hand")})
            err = f"{self.names[errors.most_common(1)[0][0]]} ({errors.most_common(1)[0][1]})" if errors else "-"
            lines.append(f"{self.names[t]:<12}{scored:>8}{(acc or 0):>10.3f}{self.counts[t]['no hand']:>9}  {err}")
        acc, scored = self.accuracy()
        if scored:
            lines.append(f"{'overall':<12}{scored:>8}{acc:>10.3f}")
        return "\n".join(lines)


def text(img, s, org, scale=0.6, color=WHITE, thick=1):
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    x0, y0, x1, y1 = max(x - 6, 0), max(y - th - 6, 0), min(x + tw + 6, img.shape[1]), min(y + base + 4, img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_hand(img, landmarks):
    h, w = img.shape[:2]
    pts = (landmarks * [w, h]).astype(int)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), GREEN, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 3, GREEN, -1, cv2.LINE_AA)


def draw_overlay(img, names, pred, conf, scorer, timing, model_name, chord):
    h, w = img.shape[:2]
    if pred is None:
        text(img, "No hand found", (20, 45), 1.0, GRAY, 2)
    else:
        color = (GREEN if pred == scorer.target else RED) if scorer.active() else WHITE
        text(img, f"{names[pred]}  {conf:.0%}", (20, 45), 1.1, color, 2)
    if chord is not None:
        (tw, _), _ = cv2.getTextSize(chord, cv2.FONT_HERSHEY_SIMPLEX, 2.4, 4)
        text(img, chord, (w - tw - 30, 80), 2.4, GOLD, 4)

    if scorer.target is None:
        text(img, f"Press 1-{len(names)} to score a gesture", (20, 85), 0.6, GRAY)
    elif not scorer.active():
        text(img, f"Get ready: {names[scorer.target]}", (20, 85), 0.6, WHITE)
    else:
        acc, n = scorer.accuracy(scorer.target)
        text(img, f"Scoring {names[scorer.target]}: {acc:.1%} of {n} frames" if n else
             f"Scoring {names[scorer.target]}", (20, 85), 0.6, WHITE)
        acc, n = scorer.accuracy()
        if n:
            text(img, f"All gestures so far: {acc:.1%} of {n} frames", (20, 115), 0.6, WHITE)

    keys = "  ".join(f"{i + 1} {n}" for i, n in enumerate(names))
    text(img, keys + "   0 stop   q quit", (20, h - 20), 0.45, GRAY)
    text(img, "Chords: " + "  ".join(f"{g}={c}" for g, (c, _) in CHORDS.items()), (20, h - 48), 0.45, GRAY)
    text(img, f"{model_name} | hand {timing['hand']:.0f} ms, classify {timing['cls']:.1f} ms, "
              f"{timing['fps']:.0f} fps", (20, h - 78), 0.5, GRAY)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["knn", "mlp", "cnn"], default="knn")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-sound", action="store_true")
    args = p.parse_args()

    names = class_names()
    if args.model == "cnn":
        from train_cnn import NAME
        classifier, model_name = CNNClassifier(len(names)), NAME
    else:
        classifier, model_name = KeypointClassifier(args.model), f"{args.model}_keypoints"
    tracker = HandTracker()
    scorer = Scorer(names)
    player = ChordPlayer(sound=not args.no_sound)

    # On Windows, DirectShow caps the webcam at 10 fps; Media Foundation does not.
    for backend in ([cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]):
        cap = cv2.VideoCapture(args.camera, backend)
        if cap.isOpened():
            break
    else:
        raise SystemExit(f"Could not open camera {args.camera}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame only

    os.makedirs(RESULTS_DIR, exist_ok=True)
    prefix = os.path.join(RESULTS_DIR, f"live_{model_name}_{time.strftime('%Y%m%d_%H%M%S')}")
    log_file = open(f"{prefix}.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["time_s", "target", "scored", "prediction", "confidence", "hand_ms", "classify_ms", "total_ms",
                  "chord_played"])

    timing = {"hand": 0.0, "cls": 0.0, "fps": 0.0}
    totals, keypoints = [], []
    t_start = last = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand = tracker.find(rgb)
            t1 = time.perf_counter()
            pred, conf = classifier.classify(hand, rgb) if hand is not None else (None, 0.0)
            t2 = time.perf_counter()

            struck = player.update(names[pred] if pred is not None else None, conf)
            scored = scorer.active()
            scorer.add(pred)
            now = time.monotonic()
            timing = {"hand": (t1 - t0) * 1000, "cls": (t2 - t1) * 1000,
                      "fps": 0.9 * timing["fps"] + 0.1 / max(now - last, 1e-6)}
            last = now
            totals.append((t2 - t0) * 1000)
            keypoints.append(hand if hand is not None else np.full((21, 2), np.nan, np.float32))
            log.writerow([f"{now - t_start:.3f}", names[scorer.target] if scorer.target is not None else "",
                          int(scored), names[pred] if pred is not None else "no hand", f"{conf:.3f}",
                          f"{timing['hand']:.2f}", f"{timing['cls']:.2f}", f"{totals[-1]:.2f}", struck or ""])

            if hand is not None:
                draw_hand(frame, hand)
            draw_overlay(frame, names, pred, conf, scorer, timing, model_name,
                         CHORDS[player.playing][0] if player.playing else None)
            cv2.imshow("GestureChords", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("0"):
                scorer.target = None
            elif ord("1") <= key < ord("1") + len(names):
                scorer.set_target(key - ord("1"))
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        player.close()
        log_file.close()

    if not totals:
        return
    summary = (f"Model: {model_name}\nProcessing per frame (hand tracking + classification): "
               f"median {np.median(totals):.1f} ms, 95th percentile {np.percentile(totals, 95):.1f} ms, "
               f"{len(totals) / (time.monotonic() - t_start):.1f} fps overall\n\n"
               + (scorer.report() if scorer.counts else "No gestures were scored."))
    print("\n" + summary)
    with open(f"{prefix}_summary.txt", "w") as f:
        f.write(summary + "\n")
    h, w = rgb.shape[:2]
    np.savez(f"{prefix}_keypoints.npz", landmarks=np.stack(keypoints), width=w, height=h)


if __name__ == "__main__":
    main()
