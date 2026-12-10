"""F4 (part 1): group detections into shelf rows and order them left to right, robust to slanted photos.

Products stand on their shelf, so the *bottom* edges of facings in one row are collinear. The slant of that line is
estimated from nearest horizontal neighbours (median angle, so a few wrong pairs do not matter) and removed with a
shear; rows are then the clusters of the sheared bottom-edge coordinate separated by gaps larger than a fraction of
the median product height. If the planogram says there are R rows, ``mode="planogram"`` instead cuts at the R-1
largest gaps, which is more robust when row spacing is irregular.
"""
from __future__ import annotations

import numpy as np


def estimate_slant(boxes: np.ndarray, max_slant_deg: float = 20.0) -> float:
    """Slant of the shelf lines in radians (positive = rows descend to the right in image coordinates)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) < 4:
        return 0.0
    xc, yb = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    mh, mw = np.median(h), np.median(w)
    angles = []
    for i in range(len(b)):
        dx = xc - xc[i]
        dy = yb - yb[i]
        ok = (dx > 0.2 * mw) & (dx < 3.0 * mw) & (np.abs(dy) < 0.5 * mh)
        if ok.any():
            j = np.where(ok)[0][np.argmin(dx[ok])]
            angles.append(np.arctan2(dy[j], dx[j]))
    if len(angles) < 3:
        return 0.0
    lim = np.deg2rad(max_slant_deg)
    return float(np.clip(np.median(angles), -lim, lim))


def group_rows(boxes: np.ndarray, mode: str = "auto", gap_factor: float = 0.6, max_slant_deg: float = 20.0,
               n_rows_hint: int | None = None) -> list[list[int]]:
    """Return rows (top to bottom) as lists of box indices ordered left to right."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(b)
    if n == 0:
        return []
    theta = estimate_slant(b, max_slant_deg)
    xc, yb = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
    y = yb - xc * np.tan(theta)                         # de-slanted bottom-edge coordinate
    mh = float(np.median(b[:, 3] - b[:, 1]))
    order = np.argsort(y)
    ys = y[order]
    gaps = np.diff(ys)
    if mode == "planogram" and n_rows_hint and n_rows_hint > 1 and n > 1:
        cut_after = sorted(np.argsort(-gaps)[: min(n_rows_hint - 1, len(gaps))])
    else:
        cut_after = [i for i, g in enumerate(gaps) if g > gap_factor * mh]
    rows, start = [], 0
    for c in list(cut_after) + [n - 1]:
        idx = order[start:c + 1]
        if len(idx):
            rows.append([int(i) for i in idx[np.argsort(xc[idx])]])
        start = c + 1
    rows.sort(key=lambda r: float(np.median(y[r])))
    return rows
