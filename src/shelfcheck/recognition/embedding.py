"""k-NN retrieval over embeddings of the gallery. No classifier is trained: adding a product = embedding its image.

Each product is represented by V views: its single studio image plus ``n_views`` seeded synthetic augmentations
(blur, colour jitter, perspective, glare ...). The similarity of a query to a product is the maximum over its views.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.augment import make_views
from ..data.common import read_image
from ..utils import Timer, log, rng_for
from .backbones import Backbone
from .base import Match, Recognizer


class EmbeddingRecognizer(Recognizer):
    def __init__(self, backbone: Backbone, n_views: int = 4, augment: bool = True, seed: int = 0, name: str | None = None):
        self.backbone = backbone
        self.n_views = int(n_views) if augment else 0
        self.seed = seed
        self.name = name or backbone.name
        self._ids: list[str] = []
        self.emb = np.zeros((0, self.n_views + 1, backbone.dim), np.float32)       # (S, V, D)

    # ---- index ---------------------------------------------------------------------------------------------
    def _views_of(self, sku_id: str, img: np.ndarray) -> list[np.ndarray]:
        return make_views(img, self.n_views, rng_for(self.seed, "gallery", sku_id)) if self.n_views else [img]

    def build(self, items, progress: bool = False) -> None:
        ids, chunks, batch_imgs, batch_n = [], [], [], 0
        V = self.n_views + 1
        it = items
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(items, desc=f"indexing [{self.name}]")
            except ImportError:
                pass

        def flush():
            nonlocal batch_imgs
            if batch_imgs:
                e = self.backbone.embed(batch_imgs)
                chunks.append(e.reshape(-1, V, e.shape[-1]))
                batch_imgs = []

        for gi in it:
            try:
                img = read_image(gi.path)
            except OSError as e:
                log.warning("skipping unreadable gallery image: %s", e)
                continue
            ids.append(gi.sku_id)
            batch_imgs.extend(self._views_of(gi.sku_id, img))
            if len(batch_imgs) >= 256 * V:                  # embed 256 products at a time
                flush()
        flush()
        self._ids = ids
        self.emb = np.concatenate(chunks) if chunks else np.zeros((0, V, self.backbone.dim), np.float32)

    def add_sku(self, sku_id: str, img_rgb: np.ndarray) -> float:
        with Timer() as t:
            if sku_id in self._ids:
                self.remove_sku(sku_id)
            e = self.backbone.embed(self._views_of(sku_id, img_rgb))[None]
            self.emb = np.concatenate([self.emb, e.astype(np.float32)]) if len(self.emb) else e.astype(np.float32)
            self._ids.append(sku_id)
        return t.ms

    def remove_sku(self, sku_id: str) -> bool:
        if sku_id not in self._ids:
            return False
        i = self._ids.index(sku_id)
        self.emb = np.delete(self.emb, i, axis=0)
        self._ids.pop(i)
        return True

    def sku_ids(self) -> list[str]:
        return list(self._ids)

    def has_sku(self, sku_id: str) -> bool:
        return sku_id in self._ids

    def memory_bytes(self) -> int:
        return int(self.emb.nbytes)

    # ---- query ---------------------------------------------------------------------------------------------
    def similarity(self, crops: list[np.ndarray]) -> np.ndarray:
        """(Q, S) similarity of every crop to every product (max over views)."""
        q = self.backbone.embed(crops)
        S, V, D = self.emb.shape
        if S == 0:
            return np.zeros((len(crops), 0), np.float32)
        sims = q @ self.emb.reshape(S * V, D).T
        return sims.reshape(len(crops), S, V).max(axis=2)

    def top_k(self, crops: list[np.ndarray], k: int = 5) -> list[list[Match]]:
        if not crops:
            return []
        sims = self.similarity(crops)
        k = min(k, sims.shape[1])
        out = []
        for row in sims:
            idx = np.argpartition(-row, k - 1)[:k] if k < len(row) else np.arange(len(row))
            idx = idx[np.argsort(-row[idx])]
            out.append([Match(self._ids[i], float(row[i])) for i in idx])
        return out

    # ---- persistence ---------------------------------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "emb.npy", self.emb)
        with open(d / "meta.json", "w") as f:
            json.dump({"kind": "embedding", "name": self.name, "sku_ids": self._ids, "n_views": self.n_views,
                       "seed": self.seed, "backbone": self.backbone.descriptor()}, f)

    @classmethod
    def load(cls, directory: str | Path, backbone: Backbone) -> "EmbeddingRecognizer":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        if meta["backbone"]["dim"] != backbone.dim:
            raise ValueError(f"index at {d} was built with a {meta['backbone']['dim']}-d backbone, got {backbone.dim}-d")
        r = cls(backbone, n_views=meta["n_views"], augment=meta["n_views"] > 0, seed=meta["seed"], name=meta["name"])
        r._ids = list(meta["sku_ids"])
        r.emb = np.load(d / "emb.npy")
        return r
