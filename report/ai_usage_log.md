# AI usage log

This project used Codex as a coding assistant. The log records tasks and checks; the student team must review it, add member-specific verification, and be able to explain the submitted code.

## Work performed

| Task | AI assistance | What was verified or changed by the team |
|---|---|---|
| Existing application integration | Inspected the Python pipeline, report schema, model/index loading, and `viewer3d` source. Added the local Flask API and wired image upload, planogram upload, report downloads, annotated image, and report data into the existing viewer. | Verified locally: `/api/health` returned ready; one actual CPU audit on the supplied shelf/planogram generated JSON, CSV, and annotated-image artifacts. Student review and browser visual review remain required. |
| Detector loading | Added discovery for the supplied named experiment checkpoint and avoided initializing pretrained weights when loading a complete checkpoint. | Confirm architecture against checkpoint and reproduce an audit before submission. |
| Viewer result provenance | Removed the silent fallback to synthetic data and embedded the supplied real inference report in the viewer. | Verify the page shows `192.jpg` and its saved report counts; use the explicit Demo shelf button only for the synthetic example. |
| Requirement evidence | Compared files with the CSE437 common requirements and added an honest dataset manifest, ignore rules, and this usage log. | Dataset release versions and download dates were not present in the handoff and remain unverified. |
| Error analysis | Added category-specific experiments as proposals, clearly marked as unrun. | Inspect actual generated failure mosaics and record ablation outcomes; do not claim a proposed fix helped until measured. |

## Failures and limitations

- The first PyTorch download took several minutes but completed in the project-local `.venv`; the install itself did not produce model results.
- No full SKU-110K or GP-180 split, frozen split files, repository `.git` metadata, or model training log was included. Benchmark evaluation and frozen-split provenance therefore cannot be reproduced from this handoff alone.
- The supplied detector checkpoint is described in the handoff as an emergency 250-iteration run, with preliminary validation AP50 around 0.387 on 20 images. This is not a held-out test result and is not reported as one.
- The bundled `results/real_demo/192_report.json` is one real sample audit. Its counts and compliance are not benchmark metrics.
- A fresh CPU inference of the supplied sample took about 70.1 seconds and returned a different single-sample count from the saved T4 report. The two single runs are not a benchmark or a reliable performance comparison; investigate config/checkpoint parity during student review.
- No coding subagents were used for this work.

## Student verification to complete

- Names and responsibilities of all team members: **TODO**.
- Explain the model-loading, inference, report serialization, planogram alignment, and UI/API paths in a live code review: **TODO**.
- Record a commit or experiment and measured outcome for each proposed error-analysis fix: **TODO**.
