"""Fine-tune an ImageNet-pretrained MobileNetV3-Small on the hand crops, on CPU.

Usage:
    python train_cnn.py
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import MODELS_DIR, class_names, load_split, ms_per_call, save_results

NAME = "cnn_mobilenet_v3_small"
CHECKPOINT = os.path.join(MODELS_DIR, f"{NAME}.pt")
EPOCHS, BATCH, LR, SEED = 8, 64, 1e-3, 0
NORMALIZE = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet statistics


def to_tensor(image):
    """uint8 (H, W, 3) -> float (3, H, W) in [0, 1]."""
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


class HandCrops(Dataset):
    def __init__(self, images, labels, train):
        self.images, self.labels = images, labels
        self.tf = T.Compose([
            T.RandomResizedCrop(images.shape[1], scale=(0.75, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(0.3, 0.3, 0.3),
            NORMALIZE,
        ]) if train else NORMALIZE

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.tf(to_tensor(self.images[i])), int(self.labels[i])


def build_model(n_classes, pretrained):
    model = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_classes)
    return model


def load_trained_cnn(n_classes):
    model = build_model(n_classes, pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT))
    return model.eval()


@torch.no_grad()
def predict(model, images, labels):
    model.eval()
    loader = DataLoader(HandCrops(images, labels, train=False), batch_size=256)
    return torch.cat([model(x).argmax(1) for x, _ in loader]).numpy()


def main():
    torch.manual_seed(SEED)
    names = class_names()
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    loader = DataLoader(HandCrops(train["images"], train["labels"], train=True), batch_size=BATCH, shuffle=True)

    model = build_model(len(names), pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    os.makedirs(MODELS_DIR, exist_ok=True)
    best_val, history, start_all = -1.0, [], time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total_loss, seen = time.time(), 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        val_acc = float((predict(model, val["images"], val["labels"]) == val["labels"]).mean())
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "val_accuracy": val_acc})
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), CHECKPOINT)
        print(f"Epoch {epoch}/{EPOCHS}: train loss {total_loss / seen:.3f}, val accuracy {val_acc:.3f}, "
              f"{time.time() - start:.0f}s")

    model = load_trained_cnn(len(names))
    test_pred = predict(model, test["images"], test["labels"])
    samples = [NORMALIZE(to_tensor(test["images"][i]))[None]
               for i in np.random.default_rng(SEED).integers(0, len(test["images"]), 100)]
    with torch.no_grad():
        latency = ms_per_call(model, samples)
    print(f"\nBest validation accuracy {best_val:.3f}, {latency:.1f} ms per hand")
    save_results(NAME, test["labels"], test_pred, names,
                 {"val_accuracy": best_val, "train_seconds": time.time() - start_all,
                  "ms_per_hand": latency, "history": history})


if __name__ == "__main__":
    main()
