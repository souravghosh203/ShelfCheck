#!/usr/bin/env python
"""Turn the measured results into the LaTeX tables and figures of the report. No number is typed by hand.

    python scripts/make_report_assets.py            # reads results/*.json, runs/detector/train_log.json
    python scripts/make_report_assets.py --results synth_data/results --runs synth_data/runs   # synthetic dry run

Writes report/generated/
    tab_acceptance.tex     A1-A6 measured vs required with PASS / FAIL
    tab_recognizers.tex    F2 comparison: top-1 / top-5 / rejection / drop / latency per crop / index memory
    tab_baseline.tex       C5 classical detector baseline vs the learned detector
    tab_ablations.tex      C6 ablations (if results/ablations.json exists)
    tab_latency.tex        A6 per-stage latency
    fig_openset.pdf        C4 / F3: the validation trade-off curve with the chosen threshold
    fig_loss.pdf           detector training loss and validation AP
    numbers.tex            \\newcommand macros for every number quoted in the text (e.g. \\AOneMap)
Every table is a `booktabs` tabular so the report only needs \\input{generated/tab_*.tex}. A table whose source file is
missing is written as an explicit "NOT RUN" stub instead of being left out or filled with invented values (C8).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def esc(s: str) -> str:
    s = str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
    return s.replace(">=", "$\\geq$").replace("<=", "$\\leq$")


def pct(v, d=1):
    return "--" if v is None else f"{100 * v:.{d}f}"


def tab(cols: str, header: list[str], rows: list[list[str]], caption_note: str = "") -> str:
    out = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def stub(what: str) -> str:
    return f"\\fbox{{NOT RUN: {esc(what)}}}\n"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "report" / "generated"))
    a = ap.parse_args()
    res_dir, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R, AB, TU = load(res_dir / "results.json"), load(res_dir / "ablations.json"), load(res_dir / "tuning.json")
    TL = load(Path(a.runs) / "detector" / "train_log.json")
    macros: list[str] = []

    def macro(name, val):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    # ------------------------------------------------------------------ acceptance
    if R and R.get("pass_fail"):
        rows = []
        for r in R["pass_fail"]:
            v = r["value"]
            vs = "--" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
            res = "n/a" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
            sym = "$\\geq$" if r["op"] == ">=" else "$\\leq$"
            rows.append([r["id"], esc(r["criterion"]), vs, f"{sym}\\,{r['required']}", f"\\textbf{{{res}}}", esc(r.get("note", ""))])
        (out / "tab_acceptance.tex").write_text(tab("llrrll", ["ID", "Criterion", "Measured", "Required", "Result", "Note"], rows))
        env = R["env"]
        macro("HardwareName", esc(env.get("gpu") or env.get("cpu") or "unknown"))
        macro("ActiveRecognizer", esc(R["active_recognizer"]))
        if R.get("a1"):
            macro("AOneMap", f"{100 * R['a1']['map50']:.1f}")
            macro("AOneImages", str(R["a1"]["n_images"]))
        if R.get("a2"):
            macro("ATwoRecall", f"{100 * R['a2']['recall_primary']:.1f}")
        act = (R.get("a3_a4") or {}).get(R["active_recognizer"])
        if act:
            macro("AThreeTopOne", f"{100 * act['top1']:.1f}")
            macro("AThreeTopFive", f"{100 * act['top5']:.1f}")
            macro("AFourReject", f"{100 * act['unknown_rejection']:.1f}")
            macro("AFourDrop", f"{act['known_top1_drop_pp']:.1f}")
        if R.get("a5"):
            macro("AFiveDetect", f"{100 * R['a5']['detection_rate']:.1f}")
            macro("AFiveFalse", f"{100 * R['a5']['false_alarm_rate']:.1f}")
        if R.get("a6"):
            macro("ASixSeconds", f"{R['a6']['latency']['mean_seconds_per_image']:.2f}")
            macro("ASixIndex", f"{R['a6']['index']['max_s']:.2f}")
    else:
        (out / "tab_acceptance.tex").write_text(stub("results/results.json (run scripts/evaluate.py)"))

    # ------------------------------------------------------------------ recognisers (F2)
    if R and R.get("a3_a4"):
        rows = []
        for n, r in R["a3_a4"].items():
            star = "$^{*}$" if r.get("subsampled") else ""
            rows.append([esc(n) + star, pct(r["top1"]), pct(r["top5"]), pct(r["unknown_rejection"]), f"{r['known_top1_drop_pp']:.1f}",
                         f"{r['latency_ms_per_crop']:.1f}", f"{r['memory_mb']:.1f}"])
        (out / "tab_recognizers.tex").write_text(tab("lrrrrrr", ["Recogniser", "Top-1 \\%", "Top-5 \\%", "Unk. rej. \\%", "Drop (pp)", "ms/crop", "Index MB"], rows))
    else:
        (out / "tab_recognizers.tex").write_text(stub("recogniser comparison"))

    # ------------------------------------------------------------------ baseline (C5)
    if R and R.get("baseline") and R.get("a1") and R.get("a2"):
        b = R["baseline"]
        rows = [["Classical (Canny + fill + components)", pct(b["a1"]["map50"]), pct(b["a2"]["recall_primary"]), pct(b["a2"]["precision"])],
                ["Fine-tuned Faster R-CNN (ours)", pct(R["a1"]["map50"]), pct(R["a2"]["recall_primary"]), pct(R["a2"]["precision"])]]
        (out / "tab_baseline.tex").write_text(tab("lrrr", ["Detector", "SKU-110K mAP@0.5 \\%", "GP-180 recall \\%", "GP-180 precision \\%"], rows))
    else:
        (out / "tab_baseline.tex").write_text(stub("classical baseline (evaluate.py --only baseline)"))

    # ------------------------------------------------------------------ ablations (C6)
    if AB:
        body = []
        if AB.get("tiling"):
            body += [[esc("Detector: " + r["variant"]), f"mAP {pct(r['map50'])}, recall {pct(r['recall'])}"] for r in AB["tiling"]]
        for key, title in (("augment", "Gallery"), ("backbone", "Backbone"), ("rerank", "Re-rank"), ("openset", "Open-set")):
            body += [[esc(f"{title}: " + r["variant"]), f"top-1 {pct(r['top1'])}, top-5 {pct(r['top5'])}, rej. {pct(r['unknown_rejection'])}, drop {r['known_top1_drop_pp']:.1f}\\,pp"]
                     for r in AB.get(key, [])]
        if AB.get("align"):
            body += [[esc("Alignment: " + r["variant"]), f"detected {pct(r['detection_rate'])}, false alarms {pct(r['false_alarm_rate'])}"] for r in AB["align"]]
        (out / "tab_ablations.tex").write_text(tab("ll", ["Variant", "Result on the test split"], body))
    else:
        (out / "tab_ablations.tex").write_text(stub("ablations (scripts/run_ablations.py)"))

    # ------------------------------------------------------------------ latency (A6)
    if R and R.get("a6"):
        lat = R["a6"]["latency"]
        rows = [[esc(k.replace("_ms", "")), f"{lat[k]['mean_ms']:.1f}", f"{lat[k]['p95_ms']:.1f}"] for k in ("detect_ms", "recognise_ms", "structure_ms", "total_ms")]
        (out / "tab_latency.tex").write_text(tab("lrr", ["Stage", "Mean (ms)", "p95 (ms)"], rows))
    else:
        (out / "tab_latency.tex").write_text(stub("latency (evaluate.py --only a6)"))

    # ------------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        if TU and R:
            act = R["active_recognizer"]
            curve = TU["curves"].get(act)
            thr = (R["a3_a4"].get(act) or {}).get("threshold") if R.get("a3_a4") else None
            if curve:
                fig, ax = plt.subplots(figsize=(3.4, 2.4))
                t = [c["threshold"] for c in curve]
                ax.plot(t, [100 * c["unknown_rejection"] for c in curve], label="unknown rejected")
                ax.plot(t, [100 * c["known_top1_open"] for c in curve], label="known top-1 (open-set)")
                if thr is not None:
                    ax.axvline(thr, color="k", ls="--", lw=0.8, label="chosen threshold")
                ax.set_xlabel("similarity threshold"), ax.set_ylabel("%"), ax.legend(frameon=False)
                ax.set_title(f"Open-set trade-off on validation ({act})")
                fig.tight_layout()
                fig.savefig(out / "fig_openset.pdf")
                plt.close(fig)
        if TL:
            hist = TL["history"]
            tr = [(h["iter"], h["loss"]) for h in hist if "loss" in h]
            va = [(h["iter"], h["val_ap50"]) for h in hist if "val_ap50" in h]
            if tr:
                fig, ax = plt.subplots(figsize=(3.4, 2.4))
                ax.plot(*zip(*tr), lw=0.8, label="train loss")
                ax.set_xlabel("iteration"), ax.set_ylabel("loss")
                if va:
                    ax2 = ax.twinx()
                    ax2.plot(*zip(*va), "o-", color="C1", ms=3, label="val AP@0.5")
                    ax2.set_ylabel("val AP@0.5")
                ax.set_title(f"Detector training ({TL['gpu_minutes_used']:.0f} of {TL['budget_minutes']:.0f} GPU-min)")
                fig.tight_layout()
                fig.savefig(out / "fig_loss.pdf")
                plt.close(fig)
            macro("GpuMinutesUsed", f"{TL['gpu_minutes_used']:.1f}")
            macro("TrainGpu", esc(TL["hardware"].get("gpu", TL["hardware"].get("cpu", "?"))))
    except ImportError:
        print("matplotlib missing: figures skipped")
    (out / "numbers.tex").write_text("% generated by scripts/make_report_assets.py - do not edit\n" + "\n".join(macros) + "\n")
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())), "->", out)


if __name__ == "__main__":
    main()
