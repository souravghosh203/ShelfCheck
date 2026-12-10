# ShelfCheck — Codex Handoff

This package contains the ShelfCheck source, existing viewer UI,
trained detector checkpoint, DINOv2 recognition index, sample input,
matching planogram, and real inference outputs.

## Successful demo
Sample image: store3/images/192.jpg
Planogram: s3_192.json
Detector: Faster R-CNN MobileNetV3 Large FPN
Recognizer: DINOv2
Device: CUDA (Kaggle Tesla T4)

Observed output:
- 82 facings in 4 detected rows
- Compliance: 26.7%
- Correct: 4
- Wrong: 4
- Missing: 0
- Unknown: 7
- Extra: 67
- Inference time: 4.09 seconds

Generated files are under results/real_demo/.

## Important limitations
- Detector training was an emergency 250-iteration run.
- Preliminary validation AP50 was approximately 0.387 on a 20-image
  validation subset. This is not the test-set mAP and does not meet
  the project target of 0.80.
- The 26.7% compliance is one sample audit result, not a benchmark.
- The converted Grocery Products data contains 121 valid image/
  planogram pairs; do not describe it as the official GP-180 archive.
- Preserve the existing UI. Integrate it with the actual report JSON
  and generated artifacts; do not replace it with mock data.

## Codex task
Inspect the existing code and index structure. Connect the existing
index.html UI to the real ShelfCheck backend outputs. Preserve the
current project design and make the image audit, report display,
CSV/JSON access, annotated image, and 3D viewer work using real data.
Do not fabricate model metrics or recognition results.
