"""Detection metrics: AP@IoU (single class, all-point interpolation, COCO-style greedy matching) and proposal recall."""
from __future__ import annotations

import numpy as np

from ..geometry import iou_matrix


def _match_image(det_boxes: np.ndarray, det_scores: np.ndarray, gt: np.ndarray, iou_thr: float, max_dets: int):
    """Greedy matching in descending score order. Returns (scores, is_tp) for the kept detections."""
    order = np.argsort(-det_scores)[:max_dets]
    det_boxes, det_scores = det_boxes[order], det_scores[order]
    tp = np.zeros(len(det_boxes), dtype=bool)
    if len(gt) and len(det_boxes):
        ious = iou_matrix(det_boxes, gt)
        taken = np.zeros(len(gt), dtype=bool)
        for i in range(len(det_boxes)):
            cand = np.where(~taken & (ious[i] >= iou_thr))[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                taken[j] = True
                tp[i] = True
    return det_scores, tp


def ap_at_iou(dets: list[tuple[np.ndarray, np.ndarray]], gts: list[np.ndarray], iou_thr: float = 0.5,
              max_dets: int = 300) -> dict:
    """AP over a dataset. ``dets[i] = (boxes, scores)``; ``gts[i]`` = (N, 4) boxes."""
    all_s, all_tp, n_gt = [], [], 0
    for (b, s), g in zip(dets, gts):
        n_gt += len(g)
        s_i, tp_i = _match_image(np.asarray(b).reshape(-1, 4), np.asarray(s), np.asarray(g).reshape(-1, 4), iou_thr, max_dets)
        all_s.append(s_i)
        all_tp.append(tp_i)
    if n_gt == 0:
        return {"ap": 0.0, "n_gt": 0}
    scores = np.concatenate(all_s) if all_s else np.zeros(0)
    tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    fp = 1.0 - tp
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1)) if len(f1) else 0
    return {"ap": ap, "n_gt": int(n_gt), "n_images": len(gts),
            "max_recall": float(recall[-1]) if len(recall) else 0.0,
            "best_f1": float(f1[best]) if len(f1) else 0.0,
            "best_f1_score_thr": float(scores[order][best]) if len(f1) else 0.0}


def proposal_recall(dets: list[tuple[np.ndarray, np.ndarray]], gts: list[np.ndarray], iou_thr: float = 0.5,
                    score_thr: float = 0.0) -> dict:
    """Recall/precision of the proposals with score >= score_thr.

    ``recall`` is one-to-one (each proposal can explain at most one product, the stricter and primary definition);
    ``recall_any`` is the looser definition "some proposal covers the product with IoU >= thr".
    """
    n_gt = n_det = n_match = n_cover = 0
    for (b, s), g in zip(dets, gts):
        b, s, g = np.asarray(b).reshape(-1, 4), np.asarray(s), np.asarray(g).reshape(-1, 4)
        keep = s >= score_thr
        b, s = b[keep], s[keep]
        n_gt += len(g)
        n_det += len(b)
        if len(g) and len(b):
            _, tp = _match_image(b, s, g, iou_thr, max_dets=10 ** 9)
            n_match += int(tp.sum())
            n_cover += int((iou_matrix(g, b).max(axis=1) >= iou_thr).sum())
    rec = n_match / max(n_gt, 1)
    prec = n_match / max(n_det, 1)
    return {"recall": rec, "precision": prec, "recall_any": n_cover / max(n_gt, 1),
            "f1": 2 * rec * prec / max(rec + prec, 1e-12), "n_gt": n_gt, "n_det": n_det, "score_thr": score_thr}


def best_score_threshold(dets, gts, iou_thr: float = 0.5, candidates: np.ndarray | None = None) -> tuple[float, dict]:
    """Score threshold maximising F1 (used on VALIDATION data only)."""
    if candidates is None:
        candidates = np.round(np.arange(0.05, 0.96, 0.05), 2)
    best_t, best = float(candidates[0]), None
    for t in candidates:
        r = proposal_recall(dets, gts, iou_thr, float(t))
        if best is None or r["f1"] > best["f1"]:
            best_t, best = float(t), r
    return best_t, best
