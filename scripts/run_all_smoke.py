#!/usr/bin/env python
"""Run EVERY stage of the project on the synthetic dataset, on a CPU, to prove the code works end to end.

    python scripts/run_all_smoke.py            # about 10-20 min on a laptop CPU
    python scripts/run_all_smoke.py --quick    # skips the slower recognisers and ablations (a few minutes)

The numbers this produces are CODE CHECKS ONLY: the synthetic shelves are not the real datasets and say nothing
about the acceptance criteria (requirement C8). Real results come from the Colab notebook on the real data.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CFG = ["--config", "configs/synthetic.yaml"]


def run(name: str, args: list[str], log: list) -> None:
    t0 = time.time()
    print(f"\n=== {name}: {' '.join(args)}", flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT)
    log.append((name, r.returncode, time.time() - t0))
    if r.returncode != 0:
        print(f"!!! stage '{name}' failed with exit code {r.returncode}")
        summary(log)
        sys.exit(r.returncode)


def summary(log: list) -> None:
    print("\n--- smoke run summary ---")
    for n, rc, s in log:
        print(f"{'ok  ' if rc == 0 else 'FAIL'} {n:<22} {s:6.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--iters", type=int, default=150, help="detector training iterations (CPU)")
    ap.add_argument("--fresh", action="store_true", help="regenerate the synthetic data and delete old runs")
    a = ap.parse_args()
    log: list = []
    S = "scripts/"
    recs = ["handcrafted", "resnet50"] + ([] if a.quick else ["dinov2", "clip", "sift"])
    if a.fresh or not (ROOT / "configs" / "synthetic.yaml").exists():
        run("make_synthetic_data", [S + "make_synthetic_data.py"], log)
    run("make_splits", [S + "make_splits.py", *CFG, "--force"], log)
    run("inspect_data", [S + "inspect_data.py", *CFG], log)
    run("train_detector", [S + "train_detector.py", *CFG, "--run-name", "smoke", "--max-iters", str(a.iters), "--no-resume"], log)
    det = "synth_data/runs/smoke/best.pt"
    run("build_index", [S + "build_index.py", *CFG, "--recognizer", *recs], log)
    run("tune_thresholds", [S + "tune_thresholds.py", *CFG, "--detector", det, "--recognizers", *recs], log)
    run("evaluate", [S + "evaluate.py", *CFG, "--detector", det, "--recognizers", *recs, "--active", "handcrafted", "--a5-seeds", "1"], log)
    if not a.quick:
        run("run_ablations", [S + "run_ablations.py", *CFG, "--detector", det, "--a5-seeds", "1", "--a1-max-images", "8"], log)
    run("error_analysis", [S + "error_analysis.py", *CFG, "--detector", det], log)
    run("demo_cli", [S + "demo_cli.py", *CFG, "--detector", det, "--image", "synth_data/Grocery_products/Testing/store1/images/store1_10.jpg",
                     "--planogram", "synth_data/Planogram_Dataset/planograms/s1_10.json", "--inject", "0.15", "--out", "synth_data/demo_out"], log)
    run("export_3d", [S + "export_3d.py", "--report", "synth_data/demo_out/store1_10_report.json"], log)
    run("pytest", ["-m", "pytest", "tests", "-q"], log)
    summary(log)
    print("\nAll stages ran. Remember: synthetic numbers are code checks only (C8).")


if __name__ == "__main__":
    main()
