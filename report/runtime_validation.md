# Local runtime check

Date: 2026-12-11 (Asia/Dhaka)

The integrated app was started locally at `http://127.0.0.1:8000`. `/api/health` returned `ready: true`, detector `faster_rcnn`, recognizer `dinov2`. The supplied Faster R-CNN MobileNetV3 checkpoint and DINOv2 index loaded with the configured `facebook/dinov2-small` backbone. This machine used CPU PyTorch (`2.15.0+cpu`, torchvision `0.29.2+cpu`); CUDA was not available.

The bundled `192.jpg` and `s3_192.json` were submitted to `/api/audit`. That live CPU run returned a valid `shelfcheck.report/1` report and created JSON, CSV, and annotated JPEG artifacts under the ignored `results/audits/` directory.

| Output | Value |
|---|---:|
| Detected facings | 103 |
| Correct planogram slots | 7 |
| Misplaced slots | 2 |
| Missing slots | 0 |
| Unknown slots | 6 |
| Extra detections | 88 |
| Compliance | 46.67% |
| Detection time | 44,428.90 ms |
| Recognition time | 25,608.87 ms |
| Total time | 70,111.58 ms |

The saved handoff report for this same image contains a different result (82 facings, 26.67% compliance, 4,088.09 ms) and is attributed by the handoff notes to a Kaggle T4. These two individual runs used different compute environments and may also reflect configuration/checkpoint differences. Neither is a benchmark result; do not infer accuracy or reproducibility from this comparison. The new single CPU run does not satisfy the course requirement for mean and p95 over at least 100 runs, nor the A6 T4 timing requirement.

The API returned HTTP 200 for the health endpoint, audit request, and generated CSV/annotated-image endpoints. A browser check of the visual layout remains a student verification item.
