import numpy as np

from shelfcheck.data.common import read_image
from shelfcheck.eval import protocol as P
from shelfcheck.planogram import Planogram
from shelfcheck.runtime import get_recognizer
from shelfcheck.shelf.compliance import Facing, check_compliance
from shelfcheck.recognition.openset import OpenSetDecider


def test_add_and_remove_sku_without_retraining(frozen):
    rec = get_recognizer(frozen, "handcrafted", "cpu", save=False, progress=False)
    known, unknown = P.known_unknown_sets(frozen)
    items = {g.sku_id: g for g in P.gallery_items(frozen, "all")}
    sku = sorted(unknown)[0]
    img = read_image(items[sku].path)
    assert sku not in rec.sku_ids()
    before = rec.top_k([img], 5)[0]
    assert all(m.sku_id != sku for m in before)
    ms = rec.add_sku(sku, img)
    assert ms < 30_000                                                  # brief A6: <= 30 s to index a new SKU
    after = rec.top_k([img], 5)[0]
    assert after[0].sku_id == sku and after[0].score >= before[0].score
    assert rec.remove_sku(sku) and sku not in rec.sku_ids()


def test_known_gallery_images_retrieve_themselves(frozen):
    rec = get_recognizer(frozen, "handcrafted", "cpu", save=False, progress=False)
    known, _ = P.known_unknown_sets(frozen)
    items = {g.sku_id: g for g in P.gallery_items(frozen, "all")}
    ids = sorted(known)[:12]
    top1 = [m[0].sku_id for m in rec.top_k([read_image(items[s].path) for s in ids], 1)]
    assert top1 == ids


def test_end_to_end_audit_on_truth_is_fully_compliant(frozen):
    """GT boxes + the handcrafted recogniser on the real (synthetic) test photos: the true planogram audits as >= 80 %
    compliant, and the same photos against a planogram with injected violations score strictly lower."""
    from shelfcheck.data.gp180 import load_gt, load_planogram
    from shelfcheck.pipeline import ShelfPipeline
    from shelfcheck.detection.detector import OracleDetector
    from shelfcheck.violations import inject_violations
    rec = get_recognizer(frozen, "handcrafted", "cpu", save=False, progress=False)
    it = P.gp180_items(frozen, "test")[0]
    img = read_image(it.image_path)
    skus, boxes = load_gt(it.ann_path)
    plan = load_planogram(it, bool(frozen.planogram.north_is_up))
    pipe = ShelfPipeline(frozen, OracleDetector(boxes), rec, threshold=0.0)
    ok = pipe.run(img, plan)
    broken, edits = inject_violations(plan, 0.2, 5)
    bad = pipe.run(img, broken)
    assert ok.compliance_pct() > bad.compliance_pct() and len(edits) > 0
    assert ok.compliance_pct() >= 80.0
