"""F7: annotated output image - SKU labels and violations highlighted."""
from __future__ import annotations

import cv2
import numpy as np

from .shelf.compliance import ShelfReport

# RGB
COLORS = {"correct": (46, 160, 67), "misplaced": (245, 158, 11), "missing": (220, 38, 38),
          "unknown": (147, 51, 234), "extra": (14, 165, 233), "plain": (60, 120, 220)}
LABEL = {"correct": "OK", "misplaced": "WRONG", "missing": "MISSING", "unknown": "UNKNOWN", "extra": "EXTRA"}


def short(sku: str | None, n: int = 14) -> str:
    if not sku:
        return "?"
    s = sku.split("/")[-1]
    return s if len(s) <= n else s[: n - 1] + "~"


def _dashed_rect(img, p1, p2, color, thick, dash=10):
    x1, y1 = p1
    x2, y2 = p2
    for (a, b), (c, d) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(1, int(np.hypot(c - a, d - b)))
        for t in range(0, length, dash * 2):
            e = min(t + dash, length)
            cv2.line(img, (int(a + (c - a) * t / length), int(b + (d - b) * t / length)),
                     (int(a + (c - a) * e / length), int(b + (d - b) * e / length)), color, thick)


def _label(img, text, org, color, scale):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - th - bl - 2), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - bl + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_report(img_rgb: np.ndarray, rep: ShelfReport, labels: bool = True, unknown_noncompliant: bool = True) -> np.ndarray:
    out = img_rgb.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(min(h, w) / 400)))
    scale = max(0.35, min(h, w) / 1800)
    if rep.slots:
        for s in rep.slots:
            col = COLORS[s.status]
            if s.box is None:
                continue
            b = [int(v) for v in s.box]
            if s.status == "missing":
                _dashed_rect(out, (b[0], b[1]), (b[2], b[3]), col, thick)
                if labels:
                    _label(out, "MISSING " + short(s.expected, 10), (b[0], b[1] + 14 * scale * 2), col, scale)
            else:
                cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, thick + (1 if s.status != "correct" else 0))
                if labels:
                    txt = short(s.detected) if s.status == "correct" else f"{LABEL[s.status]} {short(s.detected, 8)}>{short(s.expected, 8)}"
                    _label(out, txt, (b[0], b[1]), col, scale)
        for e in rep.extras:
            b = [int(v) for v in e["box"]]
            cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), COLORS["extra"], thick + 1)
            if labels:
                _label(out, "EXTRA " + short(e["label"], 8), (b[0], b[1]), COLORS["extra"], scale)
        c = rep.counts()
        banner = (f"compliance {rep.compliance_pct(unknown_noncompliant):.1f}%   ok {c['correct']}  wrong {c['misplaced']}  "
                  f"missing {c['missing']}  unknown {c['unknown']}  extra {c['extra']}")
    else:
        for f in rep.facings:
            b = [int(v) for v in f.box]
            col = COLORS["unknown"] if f.label.startswith("__unknown") else COLORS["plain"]
            cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, thick)
            if labels:
                _label(out, short(f.label), (b[0], b[1]), col, scale)
        banner = f"{len(rep.facings)} facings (no planogram supplied)"
    bar = max(28, int(46 * scale * 2))
    cv2.rectangle(out, (0, 0), (w, bar), (20, 24, 31), -1)
    cv2.putText(out, banner, (10, int(bar * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.25, (255, 255, 255), 2, cv2.LINE_AA)
    return out
