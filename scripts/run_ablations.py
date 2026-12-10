#!/usr/bin/env python
"""Ablation studies (requirement C6: at least two; this script runs six). Everything is measured on the frozen
GP-180 test split / SKU-110K test subset, with every tunable value chosen on VALIDATION data only (C4).

    python scripts/run_ablations.py --detector runs/detector/best.pt --active dinov2 --only tiling augment backbone rerank openset align

  tiling    detector: tiled inference + full-image pass  vs  one full-image pass        -> A1 mAP, A2 recall
  augment   gallery:  studio image only  vs  studio + synthetic views                    -> A3 / A4
  backbone  recogniser family: handcrafted, ResNet, DINOv2, CLIP (SIFT with --with-sift) -> A3 / A4
  rerank    geometric (RANSAC) re-ranking of the top candidates: off vs on               -> A3 / A4
  openset   open-set rejection: none (closed-set) vs val-tuned threshold                 -> A3 / A4
  align     shelf alignment: full model vs no top-k soft costs vs planogram-guided rows  -> A5

Each recogniser variant re-tunes its own open-set threshold on validation crops, so a variant is never penalised by
another variant's threshold. Output: results/ablations.json and results/ablations.md (tables for the report).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve  # noqa: E402
from shelfcheck.data.common import read_list  # noqa: E402
from shelfcheck.data.splits import verify_splits  # noqa: E402
from shelfcheck.eval import protocol as P  # noqa: E402
from shelfcheck.pipeline import ShelfPipeline  # noqa: E402
from shelfcheck.recognition import build_recognizer, choose_threshold  # noqa: E402
from shelfcheck.runtime import get_recognizer, load_detector  # noqa: E402
from shelfcheck.utils import log, seed_everything, setup_logging, write_json  # noqa: E402

ALL = ["tiling", "augment", "backbone", "rerank", "openset", "align"]


def fmt(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def recog_row(rec, val_crops, test_crops, known, unknown, k, cfg, thr_override=None):
    """Tune the threshold on validation crops, then report A3/A4 on test crops."""
    va = P.recognise_gt_crops(rec, val_crops, known, unknown, k)
    ks, c1, _ = P.known_correct(va)
    us = va.top1_score[va.kind == "unknown"]
    ch = choose_threshold(ks, c1, us, float(cfg.openset.target_unknown_rejection), float(cfg.openset.max_known_top1_drop_pp))
    thr = ch["threshold"] if thr_override is None else thr_override
    ta = P.recognise_gt_crops(rec, test_crops, known, unknown, k)
    r = P.a3_a4(ta, thr)
    r.update({"val_threshold": float(ch["threshold"]), "val_feasible": bool(ch["feasible"]), "n_val_unknown": int(len(us)),
              "memory_mb": rec.memory_bytes() / 1e6})
    return r


def build(cfg, name, device, **over):
    """Build an in-memory recogniser from the KNOWN gallery with config overrides (not written to disk)."""
    c = copy.deepcopy(cfg)
    for k, v in over.items():
        node = c
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = v
    rec = build_recognizer(c, name, device)
    rec.build(P.gallery_items(c, "known"), progress=False)
    return rec


def md_table(rows, cols, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(c(r) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--detector", default=None)
    ap.add_argument("--active", default=None, help="the best recogniser (default recognition.active)")
    ap.add_argument("--only", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--backbones", nargs="+", default=["handcrafted", "resnet50", "dinov2", "clip"])
    ap.add_argument("--with-sift", action="store_true", help="also run SIFT in the backbone ablation (slow)")
    ap.add_argument("--a1-max-images", type=int, default=None, help="limit SKU-110K test images for the tiling ablation")
    ap.add_argument("--a5-seeds", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    seed_everything(cfg.seed)
    verify_splits(cfg)
    out = Path(a.out) if a.out else resolve(cfg, "results_dir")
    out.mkdir(parents=True, exist_ok=True)
    active = a.active or cfg.recognition.active
    k = int(cfg.recognition.top_k)
    val_items, test_items = P.gp180_items(cfg, "val"), P.gp180_items(cfg, "test")
    known, unknown = P.known_unknown_sets(cfg)
    res: dict = {"active_recognizer": active, "n_test_images": len(test_items), "n_val_images": len(val_items)}
    md = ["# Ablation studies (GP-180 test split, thresholds tuned on validation only)\n"]
    need_crops = {"augment", "backbone", "rerank", "openset"} & set(a.only)
    val_crops = test_crops = None
    if need_crops:
        val_crops, test_crops = P.gt_crops(cfg, val_items), P.gt_crops(cfg, test_items)
    rec_cols = [lambda r: r["variant"], lambda r: fmt(r["top1"]), lambda r: fmt(r["top5"]), lambda r: fmt(r["unknown_rejection"]),
                lambda r: f"{r['known_top1_drop_pp']:.1f}", lambda r: "none" if r["threshold"] < -1e8 else f"{r['threshold']:.3f}"]
    rec_head = ["Variant", "Top-1 %", "Top-5 %", "Unknown rejected %", "Known top-1 drop (pp)", "Threshold"]

    if "tiling" in a.only:
        log.info("ablation: tiled vs full-image detection")
        det = load_detector(cfg, a.detector, a.device)
        names = read_list(resolve(cfg, "splits_dir") / "sku110k_test.txt")
        if a.a1_max_images:
            names = names[:a.a1_max_images]
        thr = float(cfg.inference.score_thr)
        rows = []
        for label, tiling in (("tiled + full-image pass (ours)", True), ("single full-image pass", False)):
            a1 = P.a1_map(cfg, det, names, tiling=tiling)
            dets, gts = P.detect_gp180(cfg, det, test_items, score_thr=0.05, tiling=tiling)
            a2 = P.a2_recall(cfg, dets, gts, thr)
            rows.append({"variant": label, "map50": a1["map50"], "ap75": a1["ap75"], "n_images_a1": a1["n_images"],
                         "recall": a2["recall_primary"], "precision": a2["precision"]})
        res["tiling"] = rows
        md += ["## Detector: tiled inference vs single pass\n",
               md_table(rows, [lambda r: r["variant"], lambda r: fmt(r["map50"]), lambda r: fmt(r["ap75"]),
                               lambda r: fmt(r["recall"]), lambda r: fmt(r["precision"])],
                        ["Variant", "SKU-110K mAP@0.5 %", "AP@0.75 %", "GP-180 recall@0.5 %", "GP-180 precision %"]) + "\n"]

    if "augment" in a.only:
        log.info("ablation: gallery augmentation")
        rows = []
        for label, over in (("studio image only (1 view)", {"recognition.augment.enabled": False}),
                            (f"studio + {cfg.recognition.augment.n_views} synthetic views (ours)", {})):
            rec = build(cfg, active, a.device, **over)
            r = recog_row(rec, val_crops, test_crops, known, unknown, k, cfg)
            r["variant"] = label
            rows.append(r)
        res["augment"] = rows
        md += [f"## Gallery augmentation ({active})\n", md_table(rows, rec_cols, rec_head) + "\n"]

    if "backbone" in a.only:
        log.info("ablation: recogniser families")
        rows = []
        for name in a.backbones + (["sift"] if a.with_sift else []):
            slow = name in ("sift", "orb")
            vc = P.gt_crops(cfg, val_items, 1500, cfg.seed) if slow else val_crops
            tc = P.gt_crops(cfg, test_items, 2500, cfg.seed) if slow else test_crops
            try:
                rec = build(cfg, name, a.device)
            except Exception as e:                                                 # e.g. weights unavailable offline
                log.warning("backbone %s skipped: %s", name, e)
                continue
            r = recog_row(rec, vc, tc, known, unknown, k, cfg)
            r["variant"] = name + (" (subsampled crops)" if slow else "")
            rows.append(r)
        res["backbone"] = rows
        md += ["## Recogniser family\n", md_table(rows, rec_cols + [lambda r: f"{r['memory_mb']:.1f}"], rec_head + ["Index MB"]) + "\n"]

    if "rerank" in a.only:
        log.info("ablation: geometric re-ranking")
        rows = []
        for label, name in ((f"{active} (embedding only)", active), (f"{active} + RANSAC re-ranking", active + "+rerank")):
            try:
                rec = build(cfg, name, a.device)
            except Exception as e:
                log.warning("rerank variant %s skipped: %s", name, e)
                continue
            r = recog_row(rec, val_crops, test_crops, known, unknown, k, cfg)
            r["variant"] = label
            rows.append(r)
        res["rerank"] = rows
        md += ["## Geometric re-ranking\n", md_table(rows, rec_cols, rec_head) + "\n"]

    if "openset" in a.only:
        log.info("ablation: open-set rejection")
        rec = get_recognizer(cfg, active, a.device)
        r_t = recog_row(rec, val_crops, test_crops, known, unknown, k, cfg)
        r_n = recog_row(rec, val_crops, test_crops, known, unknown, k, cfg, thr_override=-1e9)
        r_t["variant"], r_n["variant"] = "val-tuned threshold (ours)", "no rejection (closed-set)"
        rows = [r_n, r_t]
        res["openset"] = rows
        md += [f"## Open-set rejection ({active})\n", md_table(rows, rec_cols, rec_head) + "\n"]

    if "align" in a.only:
        log.info("ablation: alignment variants (A5)")
        det = load_detector(cfg, a.detector, a.device)
        rec = get_recognizer(cfg, active, a.device)
        seeds = [int(cfg.violations.seed) + i for i in range(a.a5_seeds)]
        rows = []
        for label, over in (("full model (ours)", {}),
                            ("no top-k soft costs", {"shelf.align.use_topk": False}),
                            ("planogram-guided rows", {"shelf.row_mode": "planogram"})):
            c = copy.deepcopy(cfg)
            for kk, v in over.items():
                node = c
                parts = kk.split(".")
                for p in parts[:-1]:
                    node = node[p]
                node[parts[-1]] = v
            r = P.a5_violations(c, ShelfPipeline(c, det, rec), test_items, oracle=False, seeds=seeds)
            rows.append({"variant": label, "detection_rate": r["detection_rate"], "false_alarm_rate": r["false_alarm_rate"],
                         "n_units": r["n_units"], "by_kind": r["detection_rate_by_kind"]})
        res["align"] = rows
        md += ["## Shelf alignment (end-to-end violation detection)\n",
               md_table(rows, [lambda r: r["variant"], lambda r: fmt(r["detection_rate"]), lambda r: fmt(r["false_alarm_rate"]),
                               lambda r: str(r["n_units"])], ["Variant", "Violations detected %", "False alarms %", "Units"]) + "\n"]

    write_json(out / "ablations.json", res)
    (out / "ablations.md").write_text("\n".join(md))
    print("\n".join(md))
    print("wrote", out / "ablations.json", "and", out / "ablations.md")


if __name__ == "__main__":
    main()
