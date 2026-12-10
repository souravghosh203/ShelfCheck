"""F3: open-set rejection by similarity threshold, and threshold selection on VALIDATION data.

A detection whose best gallery similarity is below the threshold is labelled ``unknown``. The threshold is picked so
that (A4) at least ``target_reject`` of the crops of unknown products are rejected while the top-1 accuracy on known
products drops by at most ``max_drop_pp`` percentage points compared with closed-set retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.common import UNKNOWN
from .base import Match


@dataclass
class OpenSetDecider:
    threshold: float

    def decide(self, matches: list[Match]) -> tuple[str, float]:
        if not matches:
            return UNKNOWN, 0.0
        best = matches[0]
        return (best.sku_id, best.score) if best.score >= self.threshold else (UNKNOWN, best.score)


def curve(known_scores: np.ndarray, known_correct: np.ndarray, unknown_scores: np.ndarray,
          thresholds: np.ndarray) -> list[dict]:
    """Rejection/accuracy trade-off for each threshold."""
    ks, kc, us = (np.asarray(a) for a in (known_scores, known_correct, unknown_scores))
    acc_closed = float(kc.mean()) if len(kc) else 0.0
    rows = []
    for t in thresholds:
        rej = float((us < t).mean()) if len(us) else 0.0
        acc_open = float((kc & (ks >= t)).mean()) if len(kc) else 0.0
        rows.append({"threshold": float(t), "unknown_rejection": rej, "known_top1_open": acc_open,
                     "known_top1_closed": acc_closed, "drop_pp": 100.0 * (acc_closed - acc_open),
                     "known_rejected": float((ks < t).mean()) if len(ks) else 0.0})
    return rows


def choose_threshold(known_scores, known_correct, unknown_scores, target_reject: float = 0.70,
                     max_drop_pp: float = 5.0, safety: float = 0.0) -> dict:
    """Pick the similarity threshold on validation crops.

    Among thresholds meeting both A4 constraints (with an optional ``safety`` margin on each) the one with the best
    ``reject - drop`` is chosen. If none meets both, the threshold maximising ``reject - drop`` is returned with
    ``feasible=False`` so the report can discuss the gap honestly.
    """
    ks, us = np.asarray(known_scores, float), np.asarray(unknown_scores, float)
    allv = np.unique(np.concatenate([ks, us])) if (len(ks) or len(us)) else np.array([0.5])
    cands = np.concatenate([[allv.min() - 1e-6], (allv[:-1] + allv[1:]) / 2 if len(allv) > 1 else [], [allv.max() + 1e-6]])
    if len(cands) > 800:
        cands = np.quantile(cands, np.linspace(0, 1, 800))
    rows = curve(ks, np.asarray(known_correct, bool), us, cands)
    feas = [r for r in rows if r["unknown_rejection"] >= target_reject + safety and r["drop_pp"] <= max_drop_pp - safety * 100]
    pool = feas or rows
    best = max(pool, key=lambda r: (r["unknown_rejection"] - r["drop_pp"] / 100.0, -r["threshold"]))
    return {**best, "feasible": bool(feas), "n_known": int(len(ks)), "n_unknown": int(len(us))}
