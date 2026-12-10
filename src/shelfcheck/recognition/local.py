"""(a) Local-feature recognition: SIFT / ORB keypoints, Lowe ratio test and RANSAC geometric verification.

Retrieval is two-stage so it scales to thousands of products without a classifier:
 1. shortlist - every query descriptor votes for the product owning its nearest gallery descriptor (weighted by
    how distinctive the match is); the ``shortlist`` best-voted products go on to stage 2.
 2. verification - the query is matched against each shortlisted product with the ratio test and a RANSAC
    homography; the number of geometric inliers is the similarity score.
Products added after the pool was built ("delta" products) are always verified, so indexing a new SKU is fast.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np

from ..config import Cfg
from ..utils import Timer, log
from .base import Match, Recognizer


class LocalFeatureRecognizer(Recognizer):
    def __init__(self, lcfg: Cfg | dict):
        g = lcfg.get if isinstance(lcfg, dict) else lcfg.get
        self.kind = str(g("descriptor", "sift")).lower()
        self.name = self.kind
        self.max_kp = int(g("max_keypoints", 300))
        self.canon_h = int(g("canonical_height", 256))
        self.ratio = float(g("ratio", 0.75))
        self.reproj = float(g("ransac_reproj_px", 4.0))
        self.shortlist = int(g("shortlist", 12))
        self.min_matches = int(g("min_matches", 5))
        self._ids: list[str] = []
        self._kp: list[np.ndarray] = []
        self._desc: list[np.ndarray] = []
        self._alive: list[bool] = []
        self._pool = None               # (N, D) float32 for SIFT / uint8 for ORB
        self._owner = None
        self._pool_n = 0                # number of products included in the pool
        self._flann = None
        if self.kind == "sift":
            self._det = cv2.SIFT_create(nfeatures=self.max_kp, contrastThreshold=0.02)
            self._norm = cv2.NORM_L2
        elif self.kind == "orb":
            self._det = cv2.ORB_create(nfeatures=self.max_kp, fastThreshold=10)
            self._norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"unknown local descriptor {self.kind!r}")

    # ---- features ------------------------------------------------------------------------------------------
    def extract(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        s = self.canon_h / float(h)
        gray = cv2.resize(gray, (max(16, int(round(w * s))), self.canon_h),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        kps, desc = self._det.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), None
        xy = np.asarray([k.pt for k in kps], np.float32)
        if self.kind == "sift":
            desc = np.clip(desc, 0, 255).astype(np.uint8)          # SIFT values are integral in [0, 255]
        return xy, desc

    def _as_query(self, d: np.ndarray) -> np.ndarray:
        return d.astype(np.float32) if self.kind == "sift" else d

    # ---- index ---------------------------------------------------------------------------------------------
    def build(self, items, progress: bool = False) -> None:
        self._ids, self._kp, self._desc, self._alive = [], [], [], []
        it = items
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(items, desc=f"indexing [{self.name}]")
            except ImportError:
                pass
        from ..data.common import read_image
        for gi in it:
            try:
                img = read_image(gi.path)
            except OSError as e:
                log.warning("skipping unreadable gallery image: %s", e)
                continue
            self._append(gi.sku_id, img)
        self._build_pool()

    def _append(self, sku_id: str, img: np.ndarray) -> None:
        xy, d = self.extract(img)
        self._ids.append(sku_id)
        self._kp.append(xy)
        self._desc.append(d if d is not None else np.zeros((0, 128 if self.kind == "sift" else 32), np.uint8))
        self._alive.append(True)

    def _build_pool(self) -> None:
        descs, owners = [], []
        for i, d in enumerate(self._desc):
            if self._alive[i] and len(d):
                descs.append(d)
                owners.append(np.full(len(d), i, np.int32))
        self._pool_n = len(self._ids)
        if not descs:
            self._pool = self._owner = self._flann = None
            return
        pool = np.concatenate(descs)
        self._owner = np.concatenate(owners)
        self._pool = pool.astype(np.float32) if self.kind == "sift" else pool
        if self.kind == "sift":
            self._flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
            self._flann.add([self._pool])
            self._flann.train()
        else:
            self._flann = cv2.BFMatcher(cv2.NORM_HAMMING)

    def add_sku(self, sku_id: str, img_rgb: np.ndarray) -> float:
        with Timer(sync=False) as t:
            if sku_id in self._ids:
                self.remove_sku(sku_id)
            self._append(sku_id, img_rgb)                      # the new product joins the "delta" set
        return t.ms

    def remove_sku(self, sku_id: str) -> bool:
        if sku_id not in self._ids:
            return False
        i = self._ids.index(sku_id)
        self._alive[i] = False
        self._desc[i] = self._desc[i][:0]
        self._kp[i] = self._kp[i][:0]
        self._ids[i] = f"__removed__{i}"
        return True

    def sku_ids(self) -> list[str]:
        return [s for s, a in zip(self._ids, self._alive) if a]

    def has_sku(self, sku_id: str) -> bool:
        return sku_id in self._ids

    def memory_bytes(self) -> int:
        n = sum(d.nbytes for d in self._desc) + sum(k.nbytes for k in self._kp)
        return int(n + (self._pool.nbytes if self._pool is not None else 0))

    # ---- query ---------------------------------------------------------------------------------------------
    def _vote(self, qd: np.ndarray) -> dict[int, float]:
        votes: dict[int, float] = {}
        if self._pool is None or self._flann is None or len(qd) < 2:
            return votes
        q = self._as_query(qd)
        matches = self._flann.knnMatch(q, self._pool, k=2) if self.kind == "orb" else self._flann.knnMatch(q, k=2)
        for m in matches:
            if len(m) < 2:
                continue
            w = 1.0 - m[0].distance / max(m[1].distance, 1e-6)
            if w <= 0:
                continue
            o = int(self._owner[m[0].trainIdx])
            if self._alive[o]:
                votes[o] = votes.get(o, 0.0) + w
        return votes

    def verify(self, q_xy: np.ndarray, q_desc: np.ndarray, sku_index: int) -> int:
        """Number of RANSAC-consistent matches between a query and gallery product ``sku_index``."""
        gd, gk = self._desc[sku_index], self._kp[sku_index]
        if len(gd) < 2 or len(q_desc) < 2:
            return 0
        bf = cv2.BFMatcher(self._norm)
        raw = bf.knnMatch(self._as_query(q_desc), self._as_query(gd), k=2)
        good = [m[0] for m in raw if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < self.min_matches:
            return 0
        src = np.float32([q_xy[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([gk[m.trainIdx] for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.reproj)
        return int(mask.sum()) if H is not None and mask is not None else 0

    def verify_sku(self, crop_rgb: np.ndarray, sku_id: str) -> int:
        """Inliers between a crop and a specific gallery product (used by geometric re-ranking)."""
        if sku_id not in self._ids:
            return 0
        xy, d = self.extract(crop_rgb)
        return 0 if d is None else self.verify(xy, d, self._ids.index(sku_id))

    def top_k(self, crops: list[np.ndarray], k: int = 5) -> list[list[Match]]:
        if self._pool is None and any(self._alive):
            self._build_pool()
        delta = [i for i in range(self._pool_n, len(self._ids)) if self._alive[i]]
        out = []
        for crop in crops:
            xy, d = self.extract(crop)
            if d is None:
                out.append([Match(s, 0.0) for s in self.sku_ids()[:k]])
                continue
            votes = self._vote(d)
            cand = [i for i, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:self.shortlist]]
            cand += [i for i in delta if i not in cand]
            scored = [(self.verify(xy, d, i), votes.get(i, 0.0), i) for i in cand]
            scored.sort(key=lambda t: (-t[0], -t[1]))
            res = [Match(self._ids[i], float(inl)) for inl, _, i in scored[:k]]
            if len(res) < k:                                           # pad with remaining voted products
                seen = {m.sku_id for m in res}
                for i, _ in sorted(votes.items(), key=lambda kv: -kv[1]):
                    if self._ids[i] not in seen and len(res) < k:
                        res.append(Match(self._ids[i], 0.0))
                        seen.add(self._ids[i])
            out.append(res)
        return out

    # ---- persistence ---------------------------------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        keep = [i for i, a in enumerate(self._alive) if a]
        with open(d / "local.pkl", "wb") as f:
            pickle.dump({"kind": self.kind, "ids": [self._ids[i] for i in keep], "kp": [self._kp[i] for i in keep],
                         "desc": [self._desc[i] for i in keep]}, f, protocol=4)

    @classmethod
    def load(cls, directory: str | Path, lcfg: Cfg | dict) -> "LocalFeatureRecognizer":
        with open(Path(directory) / "local.pkl", "rb") as f:                # trusted: written by save() above
            blob = pickle.load(f)
        r = cls({**dict(lcfg), "descriptor": blob["kind"]})
        r._ids, r._kp, r._desc = blob["ids"], blob["kp"], blob["desc"]
        r._alive = [True] * len(r._ids)
        r._build_pool()
        return r
