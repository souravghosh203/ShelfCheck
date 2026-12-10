"""Evaluation protocol for acceptance criteria A1-A6. Every number in the report comes from these functions.

Protocol decisions (documented in the report, see README "Protocol"):
 * Gallery = the *known* 80 % of the Grocery Products studio images; the seeded 20 % *unknown* products are removed.
 * A3 (closed-set retrieval) is measured on ground-truth crops of GP-180 test images whose product is KNOWN.
 * A4 (open set): unknown-product crops must be rejected; known-product top-1 may drop <= 5 pp versus closed-set.
 * A5 uses only slots whose product is known and that the dataset's own planogram matches to a ground-truth box
   (verified by an oracle alignment), so every expected answer is certain. Inserted SKUs come from the known gallery.
 * Thresholds (score threshold, open-set threshold) come from VALIDATION images only (scripts/tune_thresholds.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..config import Cfg, resolve
from ..data.common import UNKNOWN, read_image, read_list
from ..data.gallery import GalleryItem, scan_gallery
from ..data.gp180 import GP180Item, load_gt, load_planogram, scan_gp180
from ..data.sku110k import SKU110KDataset
from ..data.splits import load_split
from ..geometry import crop_with_pad, iou_matrix
from ..planogram import Planogram
from ..recognition.base import Match, Recognizer
from ..shelf.compliance import Facing, ShelfReport, check_compliance
from ..utils import Timer, latency_stats, log, rng_for
from ..violations import Edit, inject_violations
from .det_metrics import ap_at_iou, proposal_recall


# ----------------------------------------------------------------------------------------------- data access
def gp180_items(cfg: Cfg, split: str) -> list[GP180Item]:
    """GP-180 items of 'val' or 'test' (ids from the hash-verified split files)."""
    ids = set(load_split(cfg, f"gp180_{split}.txt"))
    items = [it for it in scan_gp180(resolve(cfg, "gp_root"), resolve(cfg, "gp180_root")) if it.image_id in ids]
    if len(items) != len(ids):
        log.warning("GP-180 %s: %d of %d listed images found on disk", split, len(items), len(ids))
    return items


def known_unknown_sets(cfg: Cfg) -> tuple[set[str], set[str]]:
    d = resolve(cfg, "splits_dir")
    load_split(cfg, "gallery_known.txt")                                   # verifies hashes
    return set(read_list(d / "gallery_known.txt")), set(read_list(d / "gallery_unknown.txt"))


def gallery_items(cfg: Cfg, which: str = "known") -> list[GalleryItem]:
    allitems = scan_gallery(resolve(cfg, "gp_root") / "Training", cfg.gallery.skip_regex, tuple(cfg.gallery.image_extensions))
    if which == "all":
        return allitems
    known, unknown = known_unknown_sets(cfg)
    keep = known if which == "known" else unknown
    return [g for g in allitems if g.sku_id in keep]


@dataclass
class GTCrops:
    crops: list[np.ndarray]
    skus: list[str]
    image_ids: list[str]
    boxes: list[list[float]]


def gt_crops(cfg: Cfg, items: list[GP180Item], max_crops: int | None = None, seed: int = 0) -> GTCrops:
    pad = float(cfg.recognition.crop_pad)
    out = GTCrops([], [], [], [])
    for it in items:
        img = read_image(it.image_path)
        skus, boxes = load_gt(it.ann_path)
        for s, b in zip(skus, boxes):
            out.crops.append(crop_with_pad(img, b, pad))
            out.skus.append(s)
            out.image_ids.append(it.image_id)
            out.boxes.append([float(v) for v in b])
    if max_crops and len(out.crops) > max_crops:
        idx = np.sort(rng_for(seed, "crop-subsample").choice(len(out.crops), size=max_crops, replace=False))
        out = GTCrops([out.crops[i] for i in idx], [out.skus[i] for i in idx], [out.image_ids[i] for i in idx],
                      [out.boxes[i] for i in idx])
    return out


# ------------------------------------------------------------------------------------------ A3 / A4 recognition
@dataclass
class RecArrays:
    """Per-crop recognition outcome used by threshold tuning and A3/A4 reporting."""
    top1: list[str]
    top1_score: np.ndarray
    topk: list[list[str]]
    kind: np.ndarray               # 'known' | 'unknown' | 'unmatched' (annotation id absent from the whole gallery)
    gt: list[str]
    latency_ms_per_crop: float = 0.0


def recognise_gt_crops(recognizer: Recognizer, crops: GTCrops, known: set[str], unknown: set[str], k: int = 5,
                       batch: int = 256) -> RecArrays:
    t0 = time.perf_counter()
    results: list[list[Match]] = []
    for i in range(0, len(crops.crops), batch):
        results.extend(recognizer.top_k(crops.crops[i:i + batch], k))
    dt = (time.perf_counter() - t0) * 1000 / max(1, len(crops.crops))
    kind = np.array(["known" if s in known else "unknown" if s in unknown else "unmatched" for s in crops.skus])
    return RecArrays(top1=[r[0].sku_id if r else UNKNOWN for r in results],
                     top1_score=np.array([r[0].score if r else 0.0 for r in results], float),
                     topk=[[m.sku_id for m in r] for r in results], kind=kind, gt=list(crops.skus), latency_ms_per_crop=dt)


def known_correct(arr: RecArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(top-1 scores of known crops, top-1 correct flags, top-k correct flags)."""
    m = arr.kind == "known"
    idx = np.where(m)[0]
    c1 = np.array([arr.top1[i] == arr.gt[i] for i in idx], bool)
    ck = np.array([arr.gt[i] in arr.topk[i] for i in idx], bool)
    return arr.top1_score[idx], c1, ck


def a3_a4(arr: RecArrays, threshold: float) -> dict:
    ks, c1, ck = known_correct(arr)
    us = arr.top1_score[arr.kind == "unknown"]
    n_k, n_u = len(ks), len(us)
    top1, top5 = (float(c1.mean()), float(ck.mean())) if n_k else (float("nan"),) * 2
    reject = float((us < threshold).mean()) if n_u else float("nan")
    open_acc = float((c1 & (ks >= threshold)).mean()) if n_k else float("nan")
    return {"n_known_crops": int(n_k), "n_unknown_crops": int(n_u), "n_unmatched_crops": int((arr.kind == "unmatched").sum()),
            "top1": top1, "top5": top5, "threshold": float(threshold),
            "unknown_rejection": reject, "known_top1_open": open_acc,
            "known_top1_drop_pp": 100.0 * (top1 - open_acc) if n_k else float("nan"),
            "known_rejected_rate": float((ks < threshold).mean()) if n_k else float("nan"),
            "latency_ms_per_crop": arr.latency_ms_per_crop}


# ------------------------------------------------------------------------------------------ A1 / A2 detection
def a1_map(cfg: Cfg, detector, names: list[str], tiling: bool | None = None, score_thr: float = 0.05) -> dict:
    ds = SKU110KDataset(resolve(cfg, "sku110k_root"), "test", names, max_side=10 ** 6)
    dets, gts = [], []
    for i in range(len(ds)):
        try:
            img, boxes, _ = ds.load(i)
        except OSError as e:
            log.warning("skipping unreadable SKU-110K test image: %s", e)
            continue
        b, s = detector.detect(img, score_thr=score_thr, **({} if tiling is None else {"tiling": tiling}))
        dets.append((b, s))
        gts.append(boxes)
    r50 = ap_at_iou(dets, gts, 0.5, int(cfg.eval.max_dets))
    r75 = ap_at_iou(dets, gts, 0.75, int(cfg.eval.max_dets))
    return {"map50": r50["ap"], "ap75": r75["ap"], "n_images": len(gts), "n_gt": r50["n_gt"],
            "n_images_listed": len(names), "detector": getattr(detector, "name", "?")}


def detect_gp180(cfg: Cfg, detector, items: list[GP180Item], score_thr: float = 0.05, **kw):
    dets, gts = [], []
    for it in items:
        img = read_image(it.image_path)
        _, gt_boxes = load_gt(it.ann_path)
        b, s = detector.detect(img, score_thr=score_thr, **kw)
        dets.append((b, s))
        gts.append(gt_boxes)
    return dets, gts


def a2_recall(cfg: Cfg, dets, gts, score_thr: float) -> dict:
    r = proposal_recall(dets, gts, float(cfg.eval.iou_thr), score_thr)
    r["primary_recall_is_one_to_one"] = bool(cfg.eval.proposal_recall_one_to_one)
    r["recall_primary"] = r["recall"] if cfg.eval.proposal_recall_one_to_one else r["recall_any"]
    return r


# ------------------------------------------------------------------------------------------------- A5 violations
def oracle_alignment(cfg: Cfg, plan: Planogram, gt_skus: list[str], gt_boxes: np.ndarray, width: int, height: int):
    """Align ground-truth facings with the dataset planogram. Returns (report, {uid: gt index}) for 'correct' slots."""
    facings = [Facing(i, [float(v) for v in b], 1.0, [Match(s, 1.0)], s, 1.0) for i, (s, b) in enumerate(zip(gt_skus, gt_boxes))]
    rep = check_compliance(facings, plan, cfg, "oracle", width, height)
    return rep, {s.uid: s.det_idx for s in rep.slots if s.status == "correct" and s.det_idx is not None}


def identical_run_uids(plan: Planogram, uid: int) -> list[int]:
    """uids of the contiguous block of identical-SKU slots containing ``uid`` (which one is 'extra' is undefined)."""
    for row in plan.rows:
        for c, s in enumerate(row):
            if s.uid == uid:
                lo, hi = c, c
                while lo > 0 and row[lo - 1].sku == s.sku:
                    lo -= 1
                while hi + 1 < len(row) and row[hi + 1].sku == s.sku:
                    hi += 1
                return [x.uid for x in row[lo:hi + 1]]
    return [uid]


def score_violations(rep: ShelfReport, edits: list[Edit], uid_to_gt: dict[int, int], gt_boxes: np.ndarray,
                     editable: set[int], plan: Planogram | None = None) -> dict:
    """Compare a predicted report against the known injected edits. See module docstring for definitions."""
    units, per_edit = [], []
    affected: set[int] = set()
    for e in edits:
        flags = []
        if e.kind == "swap":
            for u in e.uids:
                affected.add(u)
                s = rep.slot(u)
                flags.append(bool(s and s.status != "correct"))
        elif e.kind == "insert":
            s = rep.slot(e.uids[0])
            flags.append(bool(s and s.status != "correct"))
        elif e.kind == "remove":
            u = e.uids[0]
            affected.add(u)
            block = [x for x in (identical_run_uids(plan, u) if plan else [u]) if x in uid_to_gt]
            gb = gt_boxes[[uid_to_gt[x] for x in block]]
            flags.append(any(iou_matrix(gb, np.asarray(x["box"])[None]).max() >= 0.5 for x in rep.extras))
        units += [(e.kind, f) for f in flags]
        per_edit.append(all(flags))
    removed_boxes = np.array([gt_boxes[uid_to_gt[x]] for e in edits if e.kind == "remove"
                              for x in (identical_run_uids(plan, e.uids[0]) if plan else e.uids) if x in uid_to_gt]).reshape(-1, 4)
    unchanged = [u for u in editable if u not in affected]
    hard = unk = missing_slot = 0
    for u in unchanged:
        s = rep.slot(u)
        if s is None:
            missing_slot += 1
        elif s.status in ("misplaced", "missing"):
            hard += 1
        elif s.status == "unknown":
            unk += 1
    spurious = sum(1 for x in rep.extras
                   if not len(removed_boxes) or iou_matrix(np.asarray(x["box"])[None], removed_boxes).max() < 0.5)
    return {"units": units, "n_units": len(units), "n_flagged": sum(f for _, f in units),
            "edits_total": len(edits), "edits_fully_detected": int(sum(per_edit)),
            "unchanged_slots": len(unchanged), "false_alarm_hard": hard, "false_alarm_unknown": unk,
            "false_alarm_missing_slot": missing_slot, "spurious_extras": spurious}


def a5_violations(cfg: Cfg, pipeline, items: list[GP180Item], oracle: bool = False, seeds: list[int] | None = None,
                  max_images: int | None = None) -> dict:
    """End-to-end violation detection. ``oracle=True`` feeds ground-truth boxes AND labels (upper bound / code check).

    Detection + recognition run once per image (they do not depend on the planogram); each seed then injects a
    different set of violations into the planogram and the audit is re-run on the same facings.
    """
    known, _ = known_unknown_sets(cfg)
    pool = sorted(known)
    vc = cfg.violations
    seeds = list(seeds) if seeds else [int(vc.seed)]
    north = bool(cfg.planogram.north_is_up)
    keys = ["n_units", "n_flagged", "edits_total", "edits_fully_detected", "unchanged_slots", "false_alarm_hard",
            "false_alarm_unknown", "false_alarm_missing_slot", "spurious_extras"]
    tot = {k: 0 for k in keys}
    per_seed = {sd: {k: 0 for k in keys} for sd in seeds}
    by_kind: dict[str, list[int]] = {}
    skipped, used = [], 0
    sel = items[:max_images] if max_images else items
    for n, it in enumerate(sel):
        img = read_image(it.image_path)
        gt_skus, gt_boxes = load_gt(it.ann_path)
        plan = load_planogram(it, north)
        _, uid_to_gt = oracle_alignment(cfg, plan, gt_skus, gt_boxes, img.shape[1], img.shape[0])
        editable = {u for u, g in uid_to_gt.items() if gt_skus[g] in known}
        if len(editable) < 6:
            skipped.append(it.image_id)
            continue
        used += 1
        if oracle:
            facings = [Facing(i, [float(v) for v in b], 1.0, [Match(s, 1.0)], s, 1.0) for i, (s, b) in enumerate(zip(gt_skus, gt_boxes))]
        else:
            boxes, scores = pipeline.detector.detect(img)
            facings = pipeline.recognise(img, np.asarray(boxes).reshape(-1, 4), np.asarray(scores))
        for sd in seeds:
            edited, edits = inject_violations(plan, float(vc.rate), sd * 1000 + n, dict(vc.mix), editable, pool)
            rep = check_compliance(facings, edited, cfg, it.image_id, img.shape[1], img.shape[0])
            r = score_violations(rep, edits, uid_to_gt, gt_boxes, editable, plan)
            for k in keys:
                tot[k] += r[k]
                per_seed[sd][k] += r[k]
            for kind, f in r["units"]:
                by_kind.setdefault(kind, []).append(int(f))
    out = dict(tot)
    out["detection_rate"] = tot["n_flagged"] / max(1, tot["n_units"])
    out["false_alarm_rate"] = tot["false_alarm_hard"] / max(1, tot["unchanged_slots"])
    out["false_alarm_rate_incl_unknown"] = (tot["false_alarm_hard"] + tot["false_alarm_unknown"]
                                            + tot["false_alarm_missing_slot"]) / max(1, tot["unchanged_slots"])
    out["edit_level_detection_rate"] = tot["edits_fully_detected"] / max(1, tot["edits_total"])
    out["spurious_extras_per_image"] = tot["spurious_extras"] / max(1, used * len(seeds))
    dr = [v["n_flagged"] / max(1, v["n_units"]) for v in per_seed.values()]
    fa = [v["false_alarm_hard"] / max(1, v["unchanged_slots"]) for v in per_seed.values()]
    out.update({"detection_rate_per_seed": dr, "false_alarm_rate_per_seed": fa,
                "detection_rate_std": float(np.std(dr)), "false_alarm_rate_std": float(np.std(fa)),
                "detection_rate_by_kind": {k: float(np.mean(v)) for k, v in by_kind.items()},
                "images_used": used, "images_skipped_too_few_verifiable_slots": skipped, "oracle": oracle,
                "violation_rate": float(vc.rate), "seeds": seeds})
    return out


# ------------------------------------------------------------------------------------------- A6 speed / memory
def a6_latency(pipeline, items: list[GP180Item], n_runs: int, warmup: int, north_is_up: bool = True) -> dict:
    imgs = [(read_image(it.image_path), load_planogram(it, north_is_up), it.image_id) for it in items]
    if not imgs:
        return {"n": 0}
    stages: dict[str, list[float]] = {}
    for k in range(warmup + n_runs):
        img, plan, name = imgs[k % len(imgs)]
        rep = pipeline.run(img, plan, image_name=name)
        if k >= warmup:
            for s, v in rep.timing_ms.items():
                stages.setdefault(s, []).append(v)
    out = {s: latency_stats(v) for s, v in stages.items()}
    out["n_runs"] = n_runs
    out["n_distinct_images"] = len(imgs)
    out["mean_seconds_per_image"] = out["total_ms"]["mean_ms"] / 1000.0
    out["p95_seconds_per_image"] = out["total_ms"]["p95_ms"] / 1000.0
    return out


def a6_index_time(recognizer: Recognizer, items: list[GalleryItem], n: int = 10) -> dict:
    """Time to add NEW products (read image + embed + augment) to an existing index."""
    times = []
    for gi in items[:n]:
        with Timer() as t:
            recognizer.add_sku(gi.sku_id, read_image(gi.path))
        times.append(t.ms / 1000.0)
    return {"n": len(times), "mean_s": float(np.mean(times)) if times else float("nan"),
            "max_s": float(np.max(times)) if times else float("nan"), "memory_bytes": recognizer.memory_bytes(),
            "n_skus_in_index": len(recognizer.sku_ids())}
