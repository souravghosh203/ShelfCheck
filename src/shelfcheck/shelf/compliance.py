"""F4/F7: turn recognised facings + a planogram into per-slot statuses and an overall compliance percentage."""
from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, field

import numpy as np

from ..config import Cfg
from ..data.common import UNKNOWN
from ..planogram import Planogram
from ..recognition.base import Match
from .align import Obs, align_sequences, match_rows
from .rows import group_rows

STATUSES = ("correct", "misplaced", "missing", "unknown")


@dataclass
class Facing:
    idx: int
    box: list[float]
    det_score: float
    matches: list[Match]
    label: str                      # SKU id after open-set rejection, or UNKNOWN
    score: float                    # best similarity (before thresholding)
    row: int = -1                   # detected row (top to bottom)
    col: int = -1                   # position inside the detected row (left to right)


@dataclass
class SlotResult:
    row: int
    col: int
    uid: int
    expected: str
    status: str                     # correct | misplaced | missing | unknown
    detected: str | None = None
    score: float | None = None
    box: list[float] | None = None
    box_estimated: bool = False     # True for 'missing' slots: position interpolated from the neighbours
    det_idx: int | None = None


@dataclass
class ShelfReport:
    image_name: str
    width: int
    height: int
    planogram_name: str
    slots: list[SlotResult] = field(default_factory=list)
    extras: list[dict] = field(default_factory=list)
    facings: list[Facing] = field(default_factory=list)
    n_rows_detected: int = 0
    timing_ms: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ---- aggregates ---------------------------------------------------------------------------------------
    def counts(self) -> dict:
        c = {s: 0 for s in STATUSES}
        for s in self.slots:
            c[s.status] += 1
        c["extra"] = len(self.extras)
        return c

    def compliance_pct(self, unknown_noncompliant: bool = True) -> float:
        c = self.counts()
        denom = len(self.slots) if unknown_noncompliant else len(self.slots) - c["unknown"]
        return 100.0 * c["correct"] / denom if denom > 0 else float("nan")

    def slot(self, uid: int) -> SlotResult | None:
        return next((s for s in self.slots if s.uid == uid), None)

    # ---- output (F7) --------------------------------------------------------------------------------------
    def to_dict(self, unknown_noncompliant: bool = True) -> dict:
        rows: dict[int, list[dict]] = {}
        for s in sorted(self.slots, key=lambda s: (s.row, s.col)):
            rows.setdefault(s.row, []).append(asdict(s))
        return {
            "schema": "shelfcheck.report/1",
            "image": {"name": self.image_name, "width": self.width, "height": self.height},
            "planogram": self.planogram_name,
            "compliance_pct": round(self.compliance_pct(unknown_noncompliant), 2),
            "counts": self.counts(),
            "rows": [{"row": r, "slots": rows[r]} for r in sorted(rows)],
            "extras": self.extras,
            "facings": [{"idx": f.idx, "box": f.box, "det_score": round(float(f.det_score), 4), "label": f.label,
                         "score": round(float(f.score), 4), "row": f.row, "col": f.col,
                         "top_k": [{"sku": m.sku_id, "score": round(m.score, 4)} for m in f.matches]} for f in self.facings],
            "n_rows_detected": self.n_rows_detected,
            "timing_ms": {k: round(float(v), 2) for k, v in self.timing_ms.items()},
            "meta": self.meta,
        }

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["row", "col", "status", "expected_sku", "detected_sku", "score", "x1", "y1", "x2", "y2", "box_estimated"])
        for s in sorted(self.slots, key=lambda s: (s.row, s.col)):
            b = s.box or ["", "", "", ""]
            w.writerow([s.row, s.col, s.status, s.expected, s.detected or "", "" if s.score is None else round(s.score, 4),
                        *[round(v, 1) if v != "" else "" for v in b], int(s.box_estimated)])
        for e in self.extras:
            b = e["box"]
            w.writerow([e.get("row", ""), "", "extra", "", e["label"], round(e["score"], 4), *[round(v, 1) for v in b], 0])
        return buf.getvalue()


def _estimate_missing(ops, det_boxes: dict[int, list[float]], med_w: float, fallback_y: tuple[float, float]):
    """Interpolate a box for every 'missing' op from the facings to its left and right in the same row."""
    est: dict[int, list[float]] = {}
    i = 0
    while i < len(ops):
        if ops[i].kind != "missing":
            i += 1
            continue
        j = i
        while j < len(ops) and ops[j].kind == "missing":
            j += 1
        L = j - i
        prev = next((det_boxes[o.obs] for o in reversed(ops[:i]) if o.obs is not None and o.obs in det_boxes), None)
        nxt = next((det_boxes[o.obs] for o in ops[j:] if o.obs is not None and o.obs in det_boxes), None)
        ys = [b for b in (prev, nxt) if b is not None]
        y1 = float(np.mean([b[1] for b in ys])) if ys else fallback_y[0]
        y2 = float(np.mean([b[3] for b in ys])) if ys else fallback_y[1]
        if prev is not None and nxt is not None:
            gap = nxt[0] - prev[2]
            wi = max(gap / L, 0.5 * med_w)
            x0 = (prev[2] + nxt[0]) / 2 - wi * L / 2
        elif prev is not None:
            wi, x0 = med_w, prev[2]
        elif nxt is not None:
            wi, x0 = med_w, nxt[0] - med_w * L
        else:
            wi, x0 = med_w, 0.0
        for k in range(L):
            est[i + k] = [x0 + k * wi, y1, x0 + (k + 1) * wi, y2]
        i = j
    return est


def check_compliance(facings: list[Facing], plan: Planogram | None, cfg: Cfg, image_name: str = "",
                     width: int = 0, height: int = 0) -> ShelfReport:
    sc = cfg.shelf
    rep = ShelfReport(image_name=image_name, width=width, height=height, planogram_name=plan.name if plan else "",
                      facings=facings)
    boxes = np.asarray([f.box for f in facings], dtype=np.float64).reshape(-1, 4)
    det_rows = group_rows(boxes, mode=sc.row_mode, gap_factor=float(sc.row_gap_factor),
                          max_slant_deg=float(sc.max_slant_deg), n_rows_hint=len(plan.rows) if plan else None)
    for r, idxs in enumerate(det_rows):
        for c, i in enumerate(idxs):
            facings[i].row, facings[i].col = r, c
    rep.n_rows_detected = len(det_rows)
    if plan is None:
        return rep

    plan_seq = [[s.sku for s in row] for row in plan.rows]
    obs_rows = [[Obs(label=facings[i].label, topk={m.sku_id: m.score for m in facings[i].matches}) for i in idxs]
                for idxs in det_rows]
    med_w = float(np.median(boxes[:, 2] - boxes[:, 0])) if len(boxes) else 1.0
    fb_y = (float(boxes[:, 1].min()), float(boxes[:, 3].max())) if len(boxes) else (0.0, 1.0)

    def extra_entry(i: int, row: int) -> dict:
        f = facings[i]
        return {"det_idx": f.idx, "box": f.box, "label": f.label, "score": float(f.score), "row": row}

    for pr, dr in match_rows(plan_seq, obs_rows, sc.align):
        if pr is None:                                           # detected row that the planogram does not have
            rep.extras += [extra_entry(i, dr) for i in det_rows[dr]]
            continue
        slots = plan.rows[pr]
        if dr is None:                                           # planned row with no detections at all
            ops = align_sequences(plan_seq[pr], [], sc.align)
            idxs: list[int] = []
        else:
            idxs = det_rows[dr]
            ops = align_sequences(plan_seq[pr], obs_rows[dr], sc.align)
        det_boxes = {k: facings[i].box for k, i in enumerate(idxs)}
        est = _estimate_missing(ops, det_boxes, med_w, fb_y)
        for oi, op in enumerate(ops):
            if op.slot is None:
                rep.extras.append(extra_entry(idxs[op.obs], pr))
                continue
            slot = slots[op.slot]
            if op.obs is None:
                rep.slots.append(SlotResult(pr, op.slot, slot.uid, slot.sku, "missing", None, None, est.get(oi), True, None))
            else:
                f = facings[idxs[op.obs]]
                status = {"match": "correct", "sub": "misplaced", "unknown": "unknown"}[op.kind]
                rep.slots.append(SlotResult(pr, op.slot, slot.uid, slot.sku, status, f.label, float(f.score), f.box, False, f.idx))
    rep.slots.sort(key=lambda s: (s.row, s.col))
    return rep
