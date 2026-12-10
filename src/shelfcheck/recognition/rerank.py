"""F3 (optional): geometric re-ranking for near-identical package variants.

Global embeddings confuse variants that differ only in a small area (flavour name, a colour band). The top-N
candidates of an embedding recogniser are therefore re-scored with the number of RANSAC-verified local-feature
inliers against each candidate's studio image:
    score' = cosine + weight * min(1, inliers / inlier_saturation)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Match, Recognizer
from .embedding import EmbeddingRecognizer
from .local import LocalFeatureRecognizer


class RerankedRecognizer(Recognizer):
    def __init__(self, base: EmbeddingRecognizer, local: LocalFeatureRecognizer, topn: int = 5, weight: float = 0.15,
                 saturation: float = 25.0):
        self.base, self.local = base, local
        self.topn, self.weight, self.sat = int(topn), float(weight), float(saturation)
        self.name = base.name + "+rerank"

    def build(self, items, progress: bool = False) -> None:
        self.base.build(items, progress)
        self.local.build(items, progress)

    def add_sku(self, sku_id: str, img_rgb: np.ndarray) -> float:
        return self.base.add_sku(sku_id, img_rgb) + self.local.add_sku(sku_id, img_rgb)

    def remove_sku(self, sku_id: str) -> bool:
        a = self.base.remove_sku(sku_id)
        b = self.local.remove_sku(sku_id)
        return a or b

    def sku_ids(self) -> list[str]:
        return self.base.sku_ids()

    def has_sku(self, sku_id: str) -> bool:
        return self.base.has_sku(sku_id)

    def memory_bytes(self) -> int:
        return self.base.memory_bytes() + self.local.memory_bytes()

    def top_k(self, crops: list[np.ndarray], k: int = 5) -> list[list[Match]]:
        cands = self.base.top_k(crops, max(k, self.topn))
        out = []
        for crop, ms in zip(crops, cands):
            head, tail = ms[:self.topn], ms[self.topn:]
            rescored = [Match(m.sku_id, m.score + self.weight * min(1.0, self.local.verify_sku(crop, m.sku_id) / self.sat))
                        for m in head]
            rescored.sort(key=lambda m: -m.score)
            out.append((rescored + tail)[:k])
        return out

    def save(self, directory: str | Path) -> None:
        self.base.save(Path(directory) / "embedding")
        self.local.save(Path(directory) / "local")
