import numpy as np

from shelfcheck.detection.detector import merge_tile_detections, tile_grid
from shelfcheck.eval.det_metrics import ap_at_iou, proposal_recall
from shelfcheck.geometry import iou_matrix, nms


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    iou = iou_matrix(a, b)[0]
    assert iou[0] == 1.0 and abs(iou[1] - 1 / 3) < 1e-6 and iou[2] == 0.0


def test_nms_keeps_best_of_overlapping():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_ap_perfect_and_half():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]], float)
    perfect = (gt.copy(), np.array([0.9, 0.8, 0.7, 0.6]))
    assert abs(ap_at_iou([perfect], [gt], 0.5)["ap"] - 1.0) < 1e-9
    half = (gt[:2].copy(), np.array([0.9, 0.8]))
    assert abs(ap_at_iou([half], [gt], 0.5)["ap"] - 0.5) < 1e-6


def test_ap_penalises_false_positives_ranked_first():
    gt = np.array([[0, 0, 10, 10]], float)
    boxes = np.array([[100, 100, 110, 110], [0, 0, 10, 10]], float)
    ap = ap_at_iou([(boxes, np.array([0.9, 0.5]))], [gt], 0.5)["ap"]
    assert 0.4 < ap < 0.6


def test_proposal_recall_counts_found_gt():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    r = proposal_recall([(gt[:1].copy(), np.array([0.9]))], [gt], 0.5, 0.5)
    assert abs(r["recall"] - 0.5) < 1e-9


def test_tile_grid_covers_image_with_overlap():
    h, w, tile = 1500, 2300, 640
    tiles = tile_grid(h, w, tile, 0.25)
    cov = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in tiles:
        cov[y0:y1, x0:x1] = True
    assert cov.all() and len(tiles) > 1
    assert tile_grid(300, 300, 640, 0.25) == [(0, 0, 300, 300)]


def test_merge_drops_tile_edge_boxes_and_deduplicates():
    full = (np.array([[100, 100, 150, 200]], np.float32), np.array([0.9], np.float32), None)
    # the same product seen by a tile whose edge cuts it, plus a clean copy inside the tile
    tile_t = (0, 0, 640, 640)
    cut = np.array([[620, 100, 640, 200]], np.float32)
    dup = np.array([[101, 101, 151, 201]], np.float32)
    parts = [full, (np.concatenate([cut, dup]), np.array([0.95, 0.8], np.float32), tile_t)]
    b, s = merge_tile_detections(parts, 2000, 1000, edge_margin=8, nms_iou=0.5)
    assert len(b) == 1 and abs(float(b[0, 0]) - 100) < 2
