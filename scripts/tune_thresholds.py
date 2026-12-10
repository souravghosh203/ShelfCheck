#!/usr/bin/env python
"""Choose every tunable threshold on VALIDATION data only (requirement C4), then freeze them in configs/tuned.yaml.

  * detector score threshold (+ NMS IoU for tiled inference): maximise F1 on the 20 GP-180 validation images
  * open-set similarity threshold, per recogniser: A4 trade-off on validation crops of known / unknown products

    python scripts/tune_thresholds.py --detector runs/detector/best.pt --recognizers dinov2 clip resnet50 sift handcrafted

Never run this with test images: it only reads gp180_val.txt. Re-running overwrites configs/tuned.yaml - commit it
before running evaluate.py so the report can show that tuning preceded testing.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve, tuned_path  # noqa: E402
from shelfcheck.data.common import sha256_file  # noqa: E402
from shelfcheck.data.splits import verify_splits  # noqa: E402
from shelfcheck.eval import protocol as P  # noqa: E402
from shelfcheck.eval.det_metrics import best_score_threshold  # noqa: E402
from shelfcheck.recognition.openset import choose_threshold, curve  # noqa: E402
from shelfcheck.runtime import get_recognizer, load_detector  # noqa: E402
from shelfcheck.utils import log, setup_logging, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--detector", default=None, help="checkpoint path (default runs/detector/best.pt)")
    ap.add_argument("--recognizers", nargs="+", default=None)
    ap.add_argument("--skip-detector", action="store_true")
    ap.add_argument("--nms-grid", nargs="+", type=float, default=None, help="IoU values to try for tiled-inference NMS")
    ap.add_argument("--max-crops-slow", type=int, default=3000, help="subsample validation crops for SIFT/ORB")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    verify_splits(cfg)
    val_items = P.gp180_items(cfg, "val")
    known, unknown = P.known_unknown_sets(cfg)
    tuned: dict = {}
    report: dict = {"val_images": [it.image_id for it in val_items], "splits_sha256": sha256_file(resolve(cfg, "splits_dir") / "SHA256SUMS.txt")}

    if not a.skip_detector:
        grid = a.nms_grid or ([0.45, 0.55, 0.65] if cfg.inference.tiling.enabled else [float(cfg.inference.nms_iou)])
        det = load_detector(cfg, a.detector, a.device)
        best = None
        for nms_iou in grid:
            cfg.inference.nms_iou = nms_iou
            dets, gts = P.detect_gp180(cfg, det, val_items, score_thr=0.05)
            thr, r = best_score_threshold(dets, gts, float(cfg.eval.iou_thr))
            log.info("detector val: nms_iou %.2f -> best score_thr %.2f  F1 %.3f recall %.3f precision %.3f", nms_iou, thr, r["f1"], r["recall"], r["precision"])
            if best is None or r["f1"] > best[2]["f1"]:
                best = (nms_iou, thr, r)
        tuned["inference"] = {"score_thr": best[1], "nms_iou": best[0]}
        report["detector"] = {"nms_iou": best[0], "score_thr": best[1], "val_metrics": best[2], "grid": grid}
        cls = load_detector(cfg, "classical")
        dets, gts = P.detect_gp180(cfg, cls, val_items, score_thr=0.0)
        cthr, cr = best_score_threshold(dets, gts, float(cfg.eval.iou_thr), np.round(np.arange(0.5, 1.0, 0.05), 2))
        tuned["inference"]["classical_score_thr"] = cthr
        report["classical_detector"] = {"score_thr": cthr, "val_metrics": cr}

    names = a.recognizers or [cfg.recognition.active]
    thresholds, curves = {}, {}
    crops_all = P.gt_crops(cfg, val_items)
    for name in names:
        rec = get_recognizer(cfg, name, a.device)
        crops = crops_all if name not in ("sift", "orb") else P.gt_crops(cfg, val_items, a.max_crops_slow, cfg.seed)
        arr = P.recognise_gt_crops(rec, crops, known, unknown, int(cfg.recognition.top_k))
        ks, c1, ck = P.known_correct(arr)
        us = arr.top1_score[arr.kind == "unknown"]
        res = choose_threshold(ks, c1, us, float(cfg.openset.target_unknown_rejection), float(cfg.openset.max_known_top1_drop_pp))
        thresholds[name] = float(res["threshold"])
        grid = np.unique(np.quantile(np.concatenate([ks, us]), np.linspace(0, 1, 60))) if len(ks) + len(us) else np.array([0.5])
        curves[name] = curve(ks, c1, us, grid)
        report.setdefault("openset", {})[name] = res
        log.info("open-set val [%s]: thr %.4f  reject %.3f  drop %.2f pp  feasible=%s  (known %d, unknown %d crops)",
                 name, res["threshold"], res["unknown_rejection"], res["drop_pp"], res["feasible"], len(ks), len(us))
        if len(us) < 30:
            log.warning("only %d unknown-product validation crops: the %s threshold is noisy (report this honestly)", len(us), name)
    tuned.setdefault("openset", {})["thresholds"] = thresholds

    out = tuned_path(a.config)
    existing = yaml.safe_load(out.read_text()) if out.exists() else {}
    for sec, vals in tuned.items():
        existing.setdefault(sec, {})
        for k, v in vals.items():
            if isinstance(v, dict):
                existing[sec].setdefault(k, {}).update(v)
            else:
                existing[sec][k] = v
    out.write_text("# Written by scripts/tune_thresholds.py from VALIDATION images only. Do not edit by hand.\n" + yaml.safe_dump(existing))
    report["curves"] = curves
    write_json(resolve(cfg, "results_dir") / "tuning.json", report)
    print(f"wrote {out} and {resolve(cfg, 'results_dir') / 'tuning.json'}")


if __name__ == "__main__":
    main()
