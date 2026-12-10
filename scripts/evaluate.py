#!/usr/bin/env python
"""One command that reproduces EVERY number in the report (requirement C10) on the frozen test splits.

    python scripts/evaluate.py --detector runs/detector/best.pt --recognizers dinov2 clip resnet50 sift handcrafted --active dinov2

Writes  results/results.json   all metrics (A1-A6, baselines, environment, split hashes, tuned thresholds)
        results/pass_fail.md   each acceptance criterion: measured value vs required value
Steps can be selected with --only a1 a2 a3 a5 a6 baseline. The test split is touched ONLY here (and by
run_ablations.py / error_analysis.py); thresholds come from configs/tuned.yaml (validation only).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve, tuned_path  # noqa: E402
from shelfcheck.data.common import read_list, sha256_file  # noqa: E402
from shelfcheck.data.splits import verify_splits  # noqa: E402
from shelfcheck.eval import protocol as P  # noqa: E402
from shelfcheck.pipeline import ShelfPipeline, threshold_for  # noqa: E402
from shelfcheck.runtime import get_recognizer, load_detector  # noqa: E402
from shelfcheck.utils import hardware_info, log, seed_everything, setup_logging, write_json  # noqa: E402

STEPS = ["a1", "a2", "a3", "a5", "a6", "baseline"]


def pass_fail(res: dict, cfg) -> list[dict]:
    t = cfg.eval.thresholds
    rows = []

    def add(cid, text, value, op, req, extra=""):
        ok = None if value is None or (isinstance(value, float) and np.isnan(value)) else (value >= req if op == ">=" else value <= req)
        rows.append({"id": cid, "criterion": text, "value": value, "op": op, "required": req, "pass": ok, "note": extra})

    a1, a2, a34, a5, a6 = (res.get(k) for k in ("a1", "a2", "a3_a4", "a5", "a6"))
    if a1:
        add("A1", "mAP@0.5 on SKU-110K test subset", a1["map50"], ">=", t.a1_map50, f"{a1['n_images']} images (needs >= 500)")
    if a2:
        add("A2", "Product proposal recall@IoU0.5 on GP-180 test", a2["recall_primary"], ">=", t.a2_recall,
            "one-to-one matching" if a2["primary_recall_is_one_to_one"] else "any-proposal-covers")
    if a34:
        act = res["active_recognizer"]
        r = a34[act]
        add("A3", f"Top-1 on GP-180 GT crops ({act})", r["top1"], ">=", t.a3_top1, f"{r['n_known_crops']} known-product crops")
        add("A3", f"Top-5 on GP-180 GT crops ({act})", r["top5"], ">=", t.a3_top5)
        add("A4", "Unknown-product rejection", r["unknown_rejection"], ">=", t.a4_reject, f"{r['n_unknown_crops']} unknown crops, thr {r['threshold']:.4g}")
        add("A4", "Known-product top-1 drop (pp)", r["known_top1_drop_pp"], "<=", t.a4_max_drop_pp)
    if a5:
        add("A5", "Injected violations detected (end to end)", a5["detection_rate"], ">=", t.a5_detect, f"{a5['n_units']} violation units, {len(a5['seeds'])} seeds")
        add("A5", "False alarms on unchanged slots", a5["false_alarm_rate"], "<=", t.a5_false_alarm, f"{a5['unchanged_slots']} unchanged slots")
    if a6:
        hw = res["env"].get("gpu", "CPU only")
        add("A6", f"Seconds per shelf image (mean, {hw})", a6["latency"]["mean_seconds_per_image"], "<=", t.a6_seconds_per_image,
            "brief requires a T4-class GPU" if "T4" not in hw else "T4")
        add("A6", "Seconds to index a new SKU (max)", a6["index"]["max_s"], "<=", t.a6_index_seconds)
    return rows


def write_pass_fail(rows: list[dict], path: Path, note: str = "") -> None:
    lines = ["# Acceptance criteria: measured vs required\n", note, "\n| ID | Criterion | Measured | Required | Result | Note |", "|---|---|---|---|---|---|"]
    for r in rows:
        v = r["value"]
        vs = "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        res = "n/a" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        lines.append(f"| {r['id']} | {r['criterion']} | {vs} | {r['op']} {r['required']} | {res} | {r['note']} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--detector", default=None, help="checkpoint path (default runs/detector/best.pt)")
    ap.add_argument("--recognizers", nargs="+", default=None, help="recognisers compared in A3/A4 (default: the active one)")
    ap.add_argument("--active", default=None, help="the 'best approach' used for A5/A6 (default recognition.active)")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--a5-seeds", type=int, default=3)
    ap.add_argument("--max-crops-slow", type=int, default=4000, help="subsample GT crops for SIFT/ORB (they are slow); recorded in results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    seed_everything(cfg.seed)
    verify_splits(cfg)
    out = Path(a.out) if a.out else resolve(cfg, "results_dir")
    out.mkdir(parents=True, exist_ok=True)
    active = a.active or cfg.recognition.active
    names = a.recognizers or [active]
    if active not in names:
        names = [active] + names

    tp = tuned_path(a.config)
    tuned_ok = tp.exists()
    if not tuned_ok:
        log.warning("%s not found: DEFAULT thresholds are used. Run scripts/tune_thresholds.py on validation first (C4)!", tp)
    sdir = resolve(cfg, "splits_dir")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=sdir).stdout.strip() or None
    except OSError:
        commit = None
    res: dict = {"env": hardware_info(), "git_commit": commit, "active_recognizer": active, "config": cfg.to_dict(),
                 "tuned_file": str(tp), "tuned_file_exists": tuned_ok, "tuned_sha256": sha256_file(tp) if tuned_ok else None,
                 "splits_sha256": {n: sha256_file(sdir / n) for n in ("sku110k_test.txt", "gp180_val.txt", "gp180_test.txt", "gallery_known.txt", "gallery_unknown.txt")},
                 "steps": a.only}

    det = load_detector(cfg, a.detector, a.device)
    test_items = P.gp180_items(cfg, "test")
    known, unknown = P.known_unknown_sets(cfg)
    res["data"] = {"gp180_test_images": len(test_items), "gallery_known": len(known), "gallery_unknown": len(unknown)}
    thr = float(cfg.inference.score_thr)

    dets_gp = gts_gp = None
    if "a1" in a.only:
        log.info("A1: mAP on SKU-110K test subset")
        res["a1"] = P.a1_map(cfg, det, read_list(sdir / "sku110k_test.txt"))
        log.info("A1 -> %s", {k: res["a1"][k] for k in ("map50", "ap75", "n_images")})
    if "a2" in a.only:
        log.info("A2: proposal recall on GP-180 test")
        dets_gp, gts_gp = P.detect_gp180(cfg, det, test_items, score_thr=0.05)
        res["a2"] = P.a2_recall(cfg, dets_gp, gts_gp, thr)
        log.info("A2 -> recall %.3f precision %.3f (score_thr %.2f)", res["a2"]["recall"], res["a2"]["precision"], thr)
    if "a3" in a.only:
        res["a3_a4"] = {}
        crops_full = P.gt_crops(cfg, test_items)
        for n in names:
            log.info("A3/A4: recogniser %s", n)
            rec = get_recognizer(cfg, n, a.device)
            slow = n in ("sift", "orb")
            crops = P.gt_crops(cfg, test_items, a.max_crops_slow, cfg.seed) if slow and len(crops_full.crops) > a.max_crops_slow else crops_full
            arr = P.recognise_gt_crops(rec, crops, known, unknown, int(cfg.recognition.top_k))
            r = P.a3_a4(arr, threshold_for(cfg, n))
            r.update({"n_crops_evaluated": len(crops.crops), "memory_mb": rec.memory_bytes() / 1e6, "n_skus": len(rec.sku_ids()),
                      "subsampled": len(crops.crops) != len(crops_full.crops)})
            res["a3_a4"][n] = r
            log.info("  %s top1 %.3f top5 %.3f reject %.3f drop %.2f pp", n, r["top1"], r["top5"], r["unknown_rejection"], r["known_top1_drop_pp"])
    pipe = None
    if "a5" in a.only or "a6" in a.only:
        pipe = ShelfPipeline(cfg, det, get_recognizer(cfg, active, a.device))
    if "a5" in a.only:
        log.info("A5: injected violations, end to end (%d seeds)", a.a5_seeds)
        seeds = [int(cfg.violations.seed) + i for i in range(a.a5_seeds)]
        res["a5"] = P.a5_violations(cfg, pipe, test_items, oracle=False, seeds=seeds)
        res["a5_oracle_code_check"] = P.a5_violations(cfg, None, test_items, oracle=True, seeds=seeds[:1])
        log.info("A5 -> detection %.3f  false alarm %.3f", res["a5"]["detection_rate"], res["a5"]["false_alarm_rate"])
    if "a6" in a.only:
        log.info("A6: latency and indexing time")
        res["a6"] = {"latency": P.a6_latency(pipe, test_items, int(cfg.eval.latency_runs), int(cfg.eval.latency_warmup), bool(cfg.planogram.north_is_up)),
                     "device": str(getattr(det, "device", "cpu")),
                     "index": P.a6_index_time(get_recognizer(cfg, active, a.device), P.gallery_items(cfg, "unknown"), 10)}
        log.info("A6 -> %.2f s/image, index %.2f s", res["a6"]["latency"]["mean_seconds_per_image"], res["a6"]["index"]["max_s"])
    if "baseline" in a.only:
        log.info("C5: classical baselines")
        cdet = load_detector(cfg, "classical")
        cthr = float(cfg.inference.get("classical_score_thr", 0.5))
        base: dict = {"classical_score_thr": cthr}
        base["a1"] = P.a1_map(cfg, cdet, read_list(sdir / "sku110k_test.txt"))
        d, g = P.detect_gp180(cfg, cdet, test_items, score_thr=0.0)
        base["a2"] = P.a2_recall(cfg, d, g, cthr)
        res["baseline"] = base
    pf = pass_fail(res, cfg)
    res["pass_fail"] = pf
    write_json(out / "results.json", res)
    note = ("" if tuned_ok else "**WARNING: thresholds were not tuned on validation (configs/tuned.yaml missing).**\n") + \
           f"Hardware: {res['env'].get('gpu', res['env'].get('cpu'))}. Splits SHA-256 verified before running.\n"
    write_pass_fail(pf, out / "pass_fail.md", note)
    print((out / "pass_fail.md").read_text())
    print("full results:", out / "results.json")


if __name__ == "__main__":
    main()
