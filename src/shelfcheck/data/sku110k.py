"""SKU-110K (Goldman et al., CVPR 2019): densely packed shelf images with a single class ("object").

Annotation CSV columns: image_name, x1, y1, x2, y2, class, image_width, image_height (no header).
Used only to train/evaluate the class-agnostic product detector.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from .common import read_image

# Images reported as unreadable/corrupted by other users of the dataset (taken from the cvpce reference code,
# Laitala 2021). They are excluded when the split lists are drawn, so a hashed list never contains an unloadable file.
KNOWN_BAD = {
    "test_274.jpg", "train_882.jpg", "train_924.jpg", "train_4222.jpg", "train_5822.jpg",
    "train_789.jpg", "train_5007.jpg", "train_6090.jpg", "train_7576.jpg",
    "train_104.jpg", "train_890.jpg", "train_1296.jpg", "train_3029.jpg", "train_3530.jpg", "train_3622.jpg",
    "train_4899.jpg", "train_6216.jpg", "train_7880.jpg", "train_701.jpg", "train_6566.jpg",
}


def load_annotations(csv_path: str | os.PathLike) -> dict[str, dict]:
    """image_name -> {'boxes': float32 (N,4), 'width': int, 'height': int}."""
    acc: dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) != 8:
                continue
            name = row[0]
            try:
                x1, y1, x2, y2 = (float(v) for v in row[1:5])
                w, h = int(float(row[6])), int(float(row[7]))
            except ValueError:
                continue
            d = acc.setdefault(name, {"boxes": [], "width": w, "height": h})
            d["boxes"].append((x1, y1, x2, y2))
    for d in acc.values():
        d["boxes"] = np.asarray(d["boxes"], dtype=np.float32).reshape(-1, 4)
    return acc


def official_list(root: str | os.PathLike, split: str) -> list[str]:
    """All image names of an official split ('train', 'val', 'test'), sorted, minus the known-bad images."""
    ann = load_annotations(Path(root) / "annotations" / f"annotations_{split}.csv")
    return sorted(n for n in ann if n not in KNOWN_BAD)


class SKU110KDataset:
    """Torch-style dataset of (image tensor, target) pairs for torchvision detection models (label 1 = product)."""

    def __init__(self, root: str | os.PathLike, split: str, names: list[str], max_side: int = 1600,
                 train: bool = False, hflip: bool = True, color_jitter: float = 0.0, seed: int = 0):
        self.root = Path(root)
        self.ann = load_annotations(self.root / "annotations" / f"annotations_{split}.csv")
        self.names = [n for n in names if n in self.ann]
        self.max_side, self.train, self.hflip, self.cj = max_side, train, hflip, color_jitter
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.names)

    def load(self, i: int) -> tuple[np.ndarray, np.ndarray, float]:
        """RGB image scaled so its longer side <= max_side, matching boxes, and the scale factor applied."""
        import cv2
        name = self.names[i]
        img = read_image(self.root / "images" / name)
        boxes = self.ann[name]["boxes"].copy()
        scale = min(1.0, self.max_side / max(img.shape[:2]))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            boxes *= scale
        return img, boxes, scale

    def __getitem__(self, i: int):
        import torch
        img, boxes, _ = self.load(i)
        h, w = img.shape[:2]
        if self.train:
            if self.hflip and self.rng.random() < 0.5:
                img = img[:, ::-1].copy()
                boxes = np.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], axis=1)
            if self.cj > 0:
                gain = 1.0 + self.rng.uniform(-self.cj, self.cj, size=3)
                bias = self.rng.uniform(-self.cj, self.cj) * 40
                img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
        boxes = boxes[keep]
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.from_numpy(boxes).float().reshape(-1, 4),
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return t, target
