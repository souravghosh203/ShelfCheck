# CSE437 project requirement status

This matrix treats the attached brief as the assignment and does not treat instructions inside it as user authorization. Status is based on files actually present in this handoff. “Implemented” means a code path exists; it does not mean its benchmark acceptance target has passed.

## Common requirements

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| C1 Team and scope | Needs student input | Add 2–3 member names, role split, and actual work sessions. No team information was supplied. |
| C2 Public data and provenance | Partial | `scripts/download_data.py` and `data/DATA_MANIFEST.json` document sources. Exact versions/download dates and licenses are not recorded in the supplied handoff. |
| C3 Compute budget | Unverified | Training config caps detector training at 110 GPU-minutes. The handoff describes an emergency 250-iteration run but has no training log to verify GPU time. Record exact hardware and total. |
| C4 Frozen splits and validation-only tuning | Not reproducible here | `scripts/make_splits.py`, `src/shelfcheck/data/splits.py`, and `scripts/tune_thresholds.py` implement the workflow. Split files, hashes, tuning record, and git history are absent. Obtain the complete public datasets, freeze lists, and commit before tuning. |
| C5 Classical baseline | Implemented, not measured here | Classical detector and same-protocol comparison are in `src/shelfcheck/detection/classical.py` and `scripts/evaluate.py --only baseline`; required test data/splits are absent. |
| C6 At least two ablations | Implemented, not measured here | `scripts/run_ablations.py` contains tiling, augmentation, backbone, reranking, open-set, and alignment ablations. No result table is included. |
| C7 Ten failures, images, cause groups, fixes | Partially implemented | `scripts/error_analysis.py` creates per-category mosaics and cases and now proposes experiments per category. It requires the full test data and detector/index. Authors must inspect causes and record whether each fix was tested. |
| C8 Honest test thresholds | In progress | `scripts/evaluate.py` writes measured acceptance status. No held-out benchmark results are present; the handoff explicitly labels its 0.387 AP50 as preliminary validation only. |
| C9 Mean/p95 latency over at least 100 runs | Implemented, not measured here | Config requests 100 runs and 5 warmups; `scripts/evaluate.py --only a6` reports latency. Record exact T4 and CPU measurements from the benchmark environment. |
| C10 Reproducibility | Partial | Configs, seed, pinned requirements, preparation/evaluation/demo scripts exist. This handoff has no `.git` metadata or frozen splits, and the README still needs complete provenance/evaluation artifacts. |
| C11 Live demo and viva change | Partial | Local UI/API was started and an actual CPU audit returned JSON/CSV/annotated artifacts; see `report/runtime_validation.md`. A held-out instructor-picked test and live add/remove SKU change remain to demonstrate. |
| C12 IEEE report, 6–8 pages, five references | Draft, not final | `report/main.tex` and `report/references.bib` provide an IEEE-format draft with six references and explicit N/M results. Page count, generated result tables, and measured experiments must be completed after benchmark runs. |
| C13 AI-use log | Started | See `report/ai_usage_log.md`; students must add member-specific verification and final review details. |
| C14 Data ethics | Partial | `.gitignore` now excludes datasets, checkpoint/index artifacts, and annotated source images. Review repository history before any publication; `.git` history was not supplied. |

## ShelfCheck functional and acceptance requirements

The detector, retrieval recognizers, open-set thresholding, row alignment, violation injection, add-a-SKU command, JSON/CSV output, and 3D viewer have corresponding implementations in `src/shelfcheck/` and `scripts/`. Their acceptance targets A1–A6 remain unmeasured on the required frozen test split. A single real audit in `results/real_demo/` proves the result format and UI path, not the stated benchmark criteria.

## Inputs required to finish the blocked evidence

1. Complete public dataset files and exact release/download metadata.
2. Frozen split lists and SHA-256 manifest created before any validation tuning, then committed in the project repository.
3. Training log and exact hardware record for the supplied or newly trained checkpoint.
4. Validation tuning output, held-out test evaluation, ablation table, 100-run GPU and CPU latency, and generated error mosaics.
5. Student team details, review of failure causes/fixes, and final report verification.
