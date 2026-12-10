#!/usr/bin/env python
"""Systematic failure analysis (requirement C7: >= 10 failure cases with a cause for each).

    python scripts/error_analysis.py --detector runs/detector/best.pt --active dinov2

Runs the full pipeline on the GP-180 TEST images, collects every failure in six categories, measures objective
factors for each one (crop size, blur, brightness, crowding, image border, sibling-product confusion), and writes

  results/error_analysis/error_analysis.md    counts per category, the most frequent confusions, factor statistics and a
                                              numbered table of >= 10 concrete cases (sampled with a fixed seed)
  results/error_analysis/<category>.png       a mosaic per category: query crop | predicted reference | true reference
  results/error_analysis/cases.json           all cases with their measurements

The script measures objective factors and lists a concrete experiment to try for each failure category. Authors must
inspect the mosaics and record whether the proposed fix was actually tested; the script does not claim an unrun fix
improved the results.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve  # noqa: E402
from shelfcheck.data.common import UNKNOWN, read_image, write_image  # noqa: E402
from shelfcheck.data.gp180 import load_gt, load_planogram  # noqa: E402
from shelfcheck.data.splits import verify_splits  # noqa: E402
from shelfcheck.eval import protocol as P  # noqa: E402
from shelfcheck.geometry import crop_with_pad, iou_matrix  # noqa: E402
from shelfcheck.pipeline import ShelfPipeline, threshold_for  # noqa: E402
from shelfcheck.runtime import get_recognizer, load_detector  # noqa: E402
from shelfcheck.utils import log, rng_for, seed_everything, setup_logging, write_json  # noqa: E402

CATS = {
    "missed_product": "Detector missed a ground-truth product (no box with IoU >= 0.5)",
    "spurious_box": "Detector box that matches no ground-truth product",
    "wrong_sku": "Known product recognised as a different SKU (top-1 wrong)",
    "false_accept": "Unknown product accepted as a known SKU (open-set failure)",
    "false_reject": "Known product rejected as unknown (open-set failure)",
    "audit_false_alarm": "End to end: a correctly stocked slot reported as non-compliant",
}

PROPOSED_FIX = {
    "missed_product": "Compare tiled inference settings and lower the detector score threshold using validation only.",
    "spurious_box": "Tune score threshold and NMS IoU on validation images; inspect duplicate/edge detections.",
    "wrong_sku": "Compare DINOv2/CLIP embeddings and optional local-feature reranking on held-out validation crops.",
    "false_accept": "Retune the open-set threshold on validation unknown crops; report the known-product accuracy trade-off.",
    "false_reject": "Retune the open-set threshold on validation known/unknown crops and quantify the rejection trade-off.",
    "audit_false_alarm": "Ablate planogram-guided row grouping and top-k alignment costs on validation shelves.",
}


def crop_factors(img, box, all_boxes, med_area):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    crop = img[max(0, int(y1)):max(1, int(y2)), max(0, int(x1)):max(1, int(x2))]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.size else np.zeros((2, 2), np.uint8)
    ov = iou_matrix(np.asarray(box, float)[None], all_boxes)[0] if len(all_boxes) else np.zeros(1)
    return {"w_px": int(x2 - x1), "h_px": int(y2 - y1), "rel_area": float((x2 - x1) * (y2 - y1) / max(1.0, med_area)),
            "blur_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "brightness": float(gray.mean()),
            "touches_border": bool(x1 < 0.01 * w or y1 < 0.01 * h or x2 > 0.99 * w or y2 > 0.99 * h),
            "crowded": bool((ov > 0.05).sum() > 1)}


def parent(sku: str) -> str:
    return sku.rsplit("/", 1)[0] if "/" in sku else sku.split("_")[0]


def tile(img, text, size=(120, 170)):
    t = cv2.resize(img, size) if img is not None else np.full((size[1], size[0], 3), 60, np.uint8)
    t = np.ascontiguousarray(t)
    cv2.rectangle(t, (0, 0), (size[0], 14), (20, 24, 31), -1)
    cv2.putText(t, text[:20], (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--detector", default=None)
    ap.add_argument("--active", default=None)
    ap.add_argument("--per-category", type=int, default=4, help="cases per category in the table / mosaics")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    seed_everything(cfg.seed)
    verify_splits(cfg)
    out = (Path(a.out) if a.out else resolve(cfg, "results_dir")) / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    active = a.active or cfg.recognition.active
    det = load_detector(cfg, a.detector, a.device)
    rec = get_recognizer(cfg, active, a.device)
    pipe = ShelfPipeline(cfg, det, rec)
    thr_det, thr_os = float(cfg.inference.score_thr), threshold_for(cfg, active)
    items = P.gp180_items(cfg, "test")
    known, unknown = P.known_unknown_sets(cfg)
    gallery_path = {g.sku_id: g.path for g in P.gallery_items(cfg, "all")}
    north = bool(cfg.planogram.north_is_up)
    cases: list[dict] = []
    imgs_cache: dict = {}

    for it in items:
        img = read_image(it.image_path)
        gt_skus, gt_boxes = load_gt(it.ann_path)
        gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
        med_area = float(np.median((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))) if len(gt_boxes) else 1.0
        boxes, scores = det.detect(img)
        keep = np.asarray(scores) >= thr_det
        boxes, scores = np.asarray(boxes).reshape(-1, 4)[keep], np.asarray(scores)[keep]
        iou = iou_matrix(gt_boxes, boxes) if len(boxes) and len(gt_boxes) else np.zeros((len(gt_boxes), len(boxes)))
        # --- detection failures
        for gi in np.where((iou.max(1) if iou.size else np.zeros(len(gt_boxes))) < 0.5)[0]:
            cases.append({"cat": "missed_product", "image": it.image_id, "box": gt_boxes[gi].tolist(), "true": gt_skus[gi],
                          "best_iou": float(iou[gi].max()) if iou.size else 0.0, **crop_factors(img, gt_boxes[gi], gt_boxes, med_area)})
        for di in np.where((iou.max(0) if iou.size else np.ones(len(boxes))) < 0.5)[0]:
            cases.append({"cat": "spurious_box", "image": it.image_id, "box": boxes[di].tolist(), "score": float(scores[di]),
                          **crop_factors(img, boxes[di], gt_boxes, med_area)})
        # --- recognition failures on ground-truth crops (isolates recognition from detection)
        matches = rec.top_k([crop_with_pad(img, b, float(cfg.recognition.crop_pad)) for b in gt_boxes], int(cfg.recognition.top_k)) if len(gt_boxes) else []
        for gi, (s, ms) in enumerate(zip(gt_skus, matches)):
            top1, sc = (ms[0].sku_id, ms[0].score) if ms else (UNKNOWN, 0.0)
            base = {"image": it.image_id, "box": gt_boxes[gi].tolist(), "true": s, "pred": top1, "score": float(sc),
                    "topk": [m.sku_id for m in ms], **crop_factors(img, gt_boxes[gi], gt_boxes, med_area)}
            if s in known and top1 != s and sc >= thr_os:
                cases.append({"cat": "wrong_sku", "sibling": parent(top1) == parent(s), "true_rank": (base["topk"].index(s) + 1) if s in base["topk"] else None, **base})
            elif s in known and top1 == s and sc < thr_os:
                cases.append({"cat": "false_reject", **base})
            elif s in unknown and sc >= thr_os:
                cases.append({"cat": "false_accept", "sibling": parent(top1) == parent(s), **base})
        # --- end-to-end on the TRUE planogram: any slot that the oracle verifies as correct but the pipeline does not
        plan = load_planogram(it, north)
        orep, uid_to_gt = P.oracle_alignment(cfg, plan, gt_skus, gt_boxes, img.shape[1], img.shape[0])
        rep = pipe.run(img, plan, boxes=boxes, det_scores=scores, image_name=it.image_id)
        for sl in rep.slots:
            g = uid_to_gt.get(sl.uid)
            if g is not None and gt_skus[g] in known and sl.status != "correct":
                cases.append({"cat": "audit_false_alarm", "image": it.image_id, "box": gt_boxes[g].tolist(), "true": gt_skus[g], "pred": sl.detected,
                              "status": sl.status, "slot": [sl.row, sl.col], **crop_factors(img, gt_boxes[g], gt_boxes, med_area)})
        imgs_cache[it.image_id] = it.image_path

    # ------------------------------------------------------------------ statistics (all failures, not just the sampled ones)
    allf = [c for c in cases]
    counts = Counter(c["cat"] for c in allf)
    conf = Counter((c["true"], c["pred"]) for c in allf if c["cat"] == "wrong_sku")
    lines = ["# Error analysis (GP-180 test split)\n",
             f"Pipeline: detector score >= {thr_det:g}, recogniser **{active}**, open-set threshold {thr_os:.4g} (all tuned on validation).",
             f"{len(items)} test images; {len(allf)} failures in total.\n", "## Failure counts\n", "| Category | Count | Meaning |", "|---|---|---|"]
    lines += [f"| `{k}` | {counts.get(k, 0)} | {v} |" for k, v in CATS.items()]
    lines += ["\n## Measured factors per category\n", "Median crop size relative to the image's median product (1.0 = typical), blur = variance of the Laplacian "
              "(lower = blurrier), share of failures that touch the image border or sit in a crowded neighbourhood (IoU > 0.05 with another product).\n",
              "| Category | n | median rel. area | median blur | median brightness | touches border % | crowded % | sibling-SKU % |", "|---|---|---|---|---|---|---|---|"]
    for k in CATS:
        cs = [c for c in allf if c["cat"] == k]
        if not cs:
            continue
        sib = [c["sibling"] for c in cs if "sibling" in c]
        lines.append(f"| `{k}` | {len(cs)} | {np.median([c['rel_area'] for c in cs]):.2f} | {np.median([c['blur_var'] for c in cs]):.0f} | "
                     f"{np.median([c['brightness'] for c in cs]):.0f} | {100 * np.mean([c['touches_border'] for c in cs]):.0f} | "
                     f"{100 * np.mean([c['crowded'] for c in cs]):.0f} | {('%.0f' % (100 * np.mean(sib))) if sib else '-'} |")
    if conf:
        lines += ["\n## Most frequent SKU confusions (true -> predicted)\n", "| True | Predicted | Count |", "|---|---|---|"]
        lines += [f"| {t} | {p} | {n} |" for (t, p), n in conf.most_common(10)]

    # ------------------------------------------------------------------ sampled cases + mosaics
    rng = rng_for(cfg.seed, "error-analysis")
    sampled = []
    for k in CATS:
        cs = [c for c in allf if c["cat"] == k]
        if not cs:
            continue
        pick = sorted(rng.choice(len(cs), size=min(a.per_category, len(cs)), replace=False).tolist())
        sampled += [cs[i] for i in pick]
        row_tiles = []
        for c in [cs[i] for i in pick]:
            img = read_image(imgs_cache[c["image"]])
            q = crop_with_pad(img, c["box"], 0.02)
            pr = gallery_path.get(c.get("pred", ""))
            tr = gallery_path.get(c.get("true", ""))
            row_tiles.append(np.hstack([tile(q, f"{c['image']}"), tile(read_image(pr) if pr else None, "pred " + (c.get("pred") or "-").split("/")[-1]),
                                        tile(read_image(tr) if tr else None, "true " + (c.get("true") or "-").split("/")[-1])]))
        if row_tiles:
            w = max(t.shape[1] for t in row_tiles)
            write_image(out / f"{k}.png", np.vstack([np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in row_tiles]))
    lines += ["\n## Sampled cases (fixed seed; mosaics in the same folder)\n",
              "The proposed fix is an experiment, not a claimed result. Record its outcome after running the corresponding ablation.",
              "| # | Category | Image | True SKU | Predicted | Measured factors | Likely cause (from the factors) | Proposed fix | Fix tested / result |", "|---|---|---|---|---|---|---|---|---|"]
    med_blur = np.median([c["blur_var"] for c in allf]) if allf else 0
    for n, c in enumerate(sampled, 1):
        tags = []
        if c["rel_area"] < 0.5:
            tags.append("small object")
        if c["blur_var"] < 0.5 * med_blur:
            tags.append("blurred")
        if c["brightness"] < 60 or c["brightness"] > 200:
            tags.append("poor exposure")
        if c["touches_border"]:
            tags.append("cut by image border")
        if c["crowded"]:
            tags.append("crowded / overlapping")
        if c.get("sibling"):
            tags.append("same-family sibling product")
        factors = f"{c['w_px']}x{c['h_px']} px, rel. area {c['rel_area']:.2f}, blur {c['blur_var']:.0f}, brightness {c['brightness']:.0f}"
        lines.append(f"| {n} | `{c['cat']}` | {c['image']} | {c.get('true', '-')} | {c.get('pred', c.get('status', '-'))} | {factors} | "
                     f"{', '.join(tags) or 'none of the measured factors stands out'} | {PROPOSED_FIX[c['cat']]} | Not run |")
    (out / "error_analysis.md").write_text("\n".join(lines) + "\n")
    write_json(out / "cases.json", {"counts": dict(counts), "cases": allf})
    print("\n".join(lines[:30]))
    print(f"\n{len(sampled)} sampled cases ({len(allf)} failures in total) -> {out}")
    if len(sampled) < 10:
        log.warning("only %d failure cases were found: C7 asks for >= 10 (try --per-category larger or analyse more images)", len(sampled))


if __name__ == "__main__":
    main()
