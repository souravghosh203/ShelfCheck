"""Classical (non-deep) product proposal baseline for requirement C5.

Pipeline from the classical part of the course, with no learning and no annotations:
    grey-scale -> Gaussian blur -> Canny edges -> dilation (closes small gaps in package outlines) ->
    fill holes (an enclosed region = candidate facing) -> connected components -> size / aspect / fill filters -> NMS.
Package outlines are usually closed edge contours, so the *interior* of each outline becomes one component. It is
expected to be clearly worse than the fine-tuned detector on real shelves (cluttered, partially occluded, low
contrast), and exactly that comparison is what C5 asks for.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..geometry import nms


class ClassicalDetector:
    name = "classical_edges_fill"

    def __init__(self, canny: tuple[int, int] | None = (40, 120), dilate: int = 1, min_area_frac: float = 3e-4,
                 max_area_frac: float = 0.10, min_aspect: float = 0.2, max_aspect: float = 1.3, min_fill: float = 0.5,
                 nms_iou: float = 0.5, work_width: int = 1000):
        self.canny, self.dilate = canny, dilate                      # canny=None -> thresholds from the image median
        self.min_area_frac, self.max_area_frac = min_area_frac, max_area_frac
        self.min_aspect, self.max_aspect, self.min_fill = min_aspect, max_aspect, min_fill
        self.nms_iou, self.work_width = nms_iou, work_width

    def detect(self, img_rgb: np.ndarray, score_thr: float | None = None, tiling=None):
        h0, w0 = img_rgb.shape[:2]
        s = min(1.0, self.work_width / w0)
        img = cv2.resize(img_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        if self.canny is None:
            med = float(np.median(gray))
            lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
        else:
            lo, hi = self.canny
        edges = cv2.Canny(gray, lo, hi)
        k = 2 * self.dilate + 1
        edges = cv2.dilate(edges, np.ones((k, k), np.uint8)) > 0
        interior = (ndi.binary_fill_holes(edges) & ~edges).astype(np.uint8)
        interior = cv2.morphologyEx(interior, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
        H, W = gray.shape
        boxes, scores = [], []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            frac = bw * bh / float(H * W)
            if frac < self.min_area_frac or frac > self.max_area_frac:
                continue
            if not (self.min_aspect <= bw / bh <= self.max_aspect):
                continue
            fill = area / float(bw * bh)
            if fill < self.min_fill:
                continue
            boxes.append([x, y, x + bw, y + bh])
            scores.append(fill)
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        boxes, scores = np.asarray(boxes, np.float32) / s, np.asarray(scores, np.float32)
        keep = nms(boxes, scores, self.nms_iou)
        boxes, scores = boxes[keep], scores[keep]
        if score_thr is not None:
            m = scores >= score_thr
            boxes, scores = boxes[m], scores[m]
        return boxes, scores
