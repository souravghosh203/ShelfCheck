# ShelfCheck: retail shelf planogram compliance with open-set SKU recognition

**Live hosted viewer:** [https://shelfcheck-delta.vercel.app](https://shelfcheck-delta.vercel.app) · **GitHub:** [souravghosh203/ShelfCheck](https://github.com/souravghosh203/ShelfCheck)

CSE437 Computer Vision, **Project 5**. Given a shelf photo and its planogram, ShelfCheck detects every product facing, recognises it from a gallery that
holds **one studio image per product** (or says *unknown*), aligns the shelf to the planogram and reports correct / misplaced / missing / unknown slots and a
compliance percentage. New products are added by indexing one image, with no retraining. An **animated 3D shelf** (Three.js) replays the pipeline for any result.

> **Status of this handoff (read first).** It includes a trained emergency detector checkpoint, a DINOv2 SKU index, one real shelf image/planogram pair,
> and a real inference report in `results/real_demo/`. The handoff notes report 82 facings, 26.7% sample compliance, and 4.09 s on a Kaggle T4 for that
> one image. These are sample-audit observations, not acceptance results. The handoff also reports preliminary validation AP50 around 0.387 on 20 images;
> this is not a test metric. The full benchmark datasets, frozen split lists, and tuning/training logs are not present in this package, so A1–A6 and several
> course-wide evidence requirements cannot be reproduced from this copy. See [PROJECT_COMPLIANCE.md](PROJECT_COMPLIANCE.md) for a requirement-by-requirement
> status. Never present synthetic or single-sample output as benchmark performance (C8).

## Quick start

```bash
pip install -r requirements.txt            # pinned; use requirements-loose.txt if Colab reports a conflict (install torch/torchvision for your CUDA first)
python scripts/download_data.py --what sku110k grocery      # + put GP-180 annotations/planograms in data/Planogram_Dataset (see script header)
python scripts/inspect_data.py             # checks layout, counts, and the planogram direction convention
python scripts/make_splits.py              # freeze splits + SHA-256, then `git commit splits/` BEFORE tuning (C4)
```

| One command each (C10) | |
|---|---|
| **Train** the detector (stops at 110 GPU-min, resumable) | `python scripts/train_detector.py` |
| **Index** the gallery / choose thresholds on **validation** | `python scripts/build_index.py --recognizer sift handcrafted resnet50 dinov2 clip` then `python scripts/tune_thresholds.py --recognizers sift handcrafted resnet50 dinov2 clip` |
| **Evaluate**: reproduces every number in the report | `python scripts/evaluate.py --recognizers sift handcrafted resnet50 dinov2 clip --active dinov2` |
| Ablations / error analysis | `python scripts/run_ablations.py --active dinov2` / `python scripts/error_analysis.py --active dinov2` |
| Report tables + figures from the JSON results | `python scripts/make_report_assets.py` |
| **Demo** (CLI) | `python scripts/demo_cli.py --image shelf.jpg --planogram plan.json --out out/` |
| **Demo** (Gradio, public link on Colab) | `python scripts/demo_app.py --share` |
| **Integrated local workbench** | `python scripts/serve_viewer.py` |
| Whole project on a CPU with synthetic data | `python scripts/run_all_smoke.py` (`--quick` for a few minutes) |

## Hosted viewer

The static viewer is deployed at [https://shelfcheck-delta.vercel.app](https://shelfcheck-delta.vercel.app). It displays the saved real inference report and annotated shelf image included in this project. Uploading a new shelf image and running the trained detector, DINOv2 recognition, planogram compliance, and violation analysis requires the local Python backend described below; Vercel hosts the viewer and its saved report, not the model runtime. See [DEPLOYMENT.md](DEPLOYMENT.md).

## Run the integrated local workbench

The existing `viewer3d/index.html` is served with a local API backed by the trained detector, the DINOv2 embedding index,
and the same detection, recognition, row alignment, planogram compliance, and violation analysis pipeline used by the CLI.
The page opens with the saved `results/real_demo/192_report.json` inference and its annotated image. Use **Choose shelf image**,
optionally select a GP-180 or ShelfCheck JSON/TXT planogram, and click **Run audit**. Results are saved under `results/audits/`
with JSON, CSV, and annotated JPG artifacts. A planogram is optional; without one the UI reports detected facings and does
not invent compliance or slot counts.

On Windows, Python 3.10–3.12 is recommended for the available PyTorch wheels:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install torch and torchvision using the selector at https://pytorch.org/get-started/locally/
# Choose the CPU build or the CUDA build matching your system.
python -m pip install -r requirements-loose.txt
python scripts/serve_viewer.py
```

Open `http://127.0.0.1:8000`. The included checkpoint is `runs/shelfcheck_t4_emergency/best.pt`; the local server uses its
MobileNetV3 Faster R-CNN architecture by default and loads the DINOv2 index from `index/dinov2/`. The first DINOv2 run may
download the configured `facebook/dinov2-small` backbone weights from Hugging Face. For a CPU-only run use
`python scripts/serve_viewer.py --device cpu`; for a different detector checkpoint pass `--detector` and its matching
`--detector-arch`.

`notebooks/run_on_colab.ipynb` runs all of this on a free T4 in order. Seeds, thresholds and paths live in `configs/default.yaml` (nothing is hard-coded);
`configs/tuned.yaml` is written by `tune_thresholds.py` from validation data only.

## Viva workflow (the "live change", within 15 minutes)

```bash
python scripts/index_sku.py --remove "<sku id 1>" --remove "<sku id 2>"     # the shelf now reports them as UNKNOWN
python scripts/index_sku.py --image <studio1.jpg> --sku-id "<sku id 1>"     # add back: prints the indexing time (A6: <= 30 s)
python scripts/index_sku.py --image <studio2.jpg> --sku-id "<sku id 2>"
# hand-edit the planogram: a .txt with one row per line, top row first, SKU ids separated by " | "  (or use the Gradio "Audit" tab)
python scripts/demo_cli.py --image <instructor's image> --planogram edited_plan.txt --out out/
```
Outputs in `out/`: annotated image, `*_report.json`, `*_report.csv`, and `*_3d.html` (open in a browser). `python scripts/index_sku.py --list` shows what the index holds.

## Requirement map

| Req | Where |
|---|---|
| F1 detector, tiled inference | `src/shelfcheck/detection/`, `scripts/train_detector.py` |
| F2 recognisers: SIFT/ORB+RANSAC, ResNet, DINOv2/CLIP, handcrafted; accuracy, latency per crop, index memory | `src/shelfcheck/recognition/`, table in `results/results.json` (`a3_a4`) |
| F3 open-set threshold (+ optional geometric re-ranking) | `recognition/openset.py`, `recognition/rerank.py`, `scripts/tune_thresholds.py` |
| F4 rows, slant, alignment, statuses, compliance % | `src/shelfcheck/shelf/` |
| F5 seeded violation injection (swap / remove / insert, 10-20 %) | `src/shelfcheck/violations.py`, `scripts/inject_violations.py` |
| F6 add-a-SKU with one indexing command | `scripts/index_sku.py` (also the Gradio Catalogue tab) |
| F7 annotated image + JSON/CSV | `scripts/demo_cli.py`, `src/shelfcheck/viz.py` |
| **3D material + animation** | `viewer3d/` (`index.html` offline, `viewer.src.html`), `scripts/export_3d.py`, `scripts/render_3d_video.py` |
| A1-A6 | `scripts/evaluate.py` -> `results/results.json`, `results/pass_fail.md` |
| C3 budget | `train.max_gpu_minutes: 110` (detector); `train_log.json` records GPU minutes |
| C4 frozen splits, hashes, validation-only tuning | `splits/SHA256SUMS.txt`; every script calls `verify_splits`; `configs/tuned.yaml` |
| C5 classical baseline | `detection/classical.py` (detector) and the handcrafted + SIFT recognisers, compared in `evaluate.py` |
| C6 ablations (6) | `scripts/run_ablations.py` |
| C7 error analysis | `scripts/error_analysis.py` -> `results/error_analysis/` (requires complete test data; fixes are proposals until evaluated) |
| C9 latency (mean and p95, 100 runs after warm-up, model loading excluded) | `evaluate.py --only a6` |
| C10 reproducibility | this README, `requirements.txt`, `configs/`, `tests/`, `scripts/`; frozen split evidence and git history are absent from this handoff |
| C12 report / C13 AI log | `report/main.tex` (to complete after test evaluation), `report/ai_usage_log.md` |
| C14 data ethics | `.gitignore` excludes data/model/index artifacts and sample annotated imagery; check repository history before publishing |

## Protocol decisions worth knowing (they are all in the code and the report)

* **Gallery = known 80 %** of the Grocery Products studio images; the other 20 % (seeded) are *unknown* and only ever used to measure rejection (A4).
* **Augmentation** happens only on the single studio image of each product (blur, colour jitter, perspective, glare, seeded).
* **A3/A4** are measured on ground-truth crops (isolates recognition from detection). **A5** runs the real detector and recogniser and scores only slots whose
  true product is in the gallery; its model-free upper bound (ground-truth boxes and labels) must be 100 % / 0 % and is unit-tested.
* **A2** uses one-to-one matching (stricter); the looser value is also logged. **Thresholds** (detector score, NMS, open-set similarity) come from validation only.
* **Open-set threshold feasibility**: if no validation threshold satisfies both A4 targets, the tuner says so (`feasible: false`) and the report must say it too.

## Dataset provenance (C2)

`data/DATA_MANIFEST.json` records known sources and explicitly marks the release dates/versions that were not supplied. Replace unknown fields from
the actual downloaded archives and retain their SHA-256 values; do not infer download dates from this handoff date.

| Dataset | URL | Version | Downloaded | Licence |
|---|---|---|---|---|
| SKU-110K | https://github.com/eg4000/SKU110K_CVPR19 | Not recorded | Not recorded | Verify source terms; research use |
| Grocery Products / GroZi-3.2k | https://drive.google.com/file/d/1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN/view | Converted subset; exact release not recorded | Not recorded | Verify source terms; handoff reports 121 valid pairs in the source conversion |
| GP-180 annotations + planograms | https://alessiotonioni.github.io/publication/planogram (+ gist fixes) | Not recorded | Not recorded | Non-commercial research per brief; verify source terms |

## Repository layout

```
configs/      default.yaml (all settings), synthetic.yaml (CPU dry run), tuned.yaml (written from validation data)
src/shelfcheck/   detection/ recognition/ shelf/ data/ eval/ + pipeline.py planogram.py violations.py viewer.py viz.py synth.py
scripts/      data, splits, train, index, tune, evaluate, ablations, error analysis, demo, 3D export/video, report assets, smoke run
viewer3d/     animated 3D shelf (Three.js r128 vendored for offline use)
notebooks/    run_on_colab.ipynb          tests/   pytest suite (32 tests)          report/   IEEE LaTeX skeleton + AI-usage log
```

## 3D viewer

`viewer3d/index.html` is a single offline file with the saved real `192.jpg` report embedded; the explicit **Demo shelf** button loads synthetic data.
For another audit: `python scripts/export_3d.py --report out/<name>_report.json` (or drop the JSON onto the page). Drag to orbit, scroll to zoom,
scrub or replay the timeline (Detect, Recognise, Structure, Align, Verdict, optional Add-a-SKU), click a product for its details, and filter by status.
`python scripts/render_3d_video.py` renders an MP4 (needs `playwright` and `ffmpeg`).

## Honest limitations

* No full held-out benchmark results are included. Expect to iterate: detector score/NMS, tile size, number of augmented views, the choice of DINOv2 variant
  (`recognition.backbones.dinov2.model_name`) and the open-set threshold are the levers; use validation only.
* The GP-180 loaders follow the public reference code; confirm them with `scripts/inspect_data.py` before trusting any number.
* The open-set threshold is estimated from a small number of validation crops of unknown products; report its uncertainty.
* The report skeleton contains `\todo{}` markers for everything that needs your own results and analysis.
