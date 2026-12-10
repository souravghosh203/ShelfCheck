"""F1: class-agnostic product detector (torchvision Faster R-CNN, 1 foreground class) with tiled inference.

Dense shelves hold hundreds of small products, so besides the usual single pass the detector can run on
overlapping full-resolution tiles (plus one down-scaled full-image pass for large products) and merge the results
with NMS. A box that touches a tile border that is not an image border is a cut product and is discarded - the
neighbouring tile sees it whole.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import Cfg
from ..geometry import nms
from ..utils import pick_device


def build_model(dcfg: Cfg, for_training: bool = False):
    import torch  # noqa: F401
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                                              FasterRCNN_ResNet50_FPN_V2_Weights,
                                              fasterrcnn_mobilenet_v3_large_fpn, fasterrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    common = dict(min_size=int(dcfg.min_size), max_size=int(dcfg.max_size),
                  box_detections_per_img=int(dcfg.box_detections_per_img),
                  rpn_pre_nms_top_n_test=int(dcfg.rpn_pre_nms_top_n_test),
                  rpn_post_nms_top_n_test=int(dcfg.rpn_post_nms_top_n_test),
                  box_nms_thresh=float(dcfg.box_nms_thresh), box_score_thresh=0.01)
    w = str(dcfg.weights).lower()
    if dcfg.arch == "fasterrcnn_resnet50_fpn_v2":
        kw = {}
        if w == "coco":
            kw = dict(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                      trainable_backbone_layers=int(dcfg.trainable_backbone_layers))
        elif w == "imagenet":
            kw = dict(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V2,
                      trainable_backbone_layers=int(dcfg.trainable_backbone_layers))
        else:
            kw = dict(weights=None, weights_backbone=None)
        model = fasterrcnn_resnet50_fpn_v2(**kw, **common)
    elif dcfg.arch == "fasterrcnn_mobilenet_v3_large_fpn":
        if w == "coco":
            kw = dict(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
                      trainable_backbone_layers=int(dcfg.trainable_backbone_layers))
        else:
            kw = dict(weights=None, weights_backbone=None)
        model = fasterrcnn_mobilenet_v3_large_fpn(**kw, **common)
    else:
        raise ValueError(f"unknown detector.arch {dcfg.arch!r}")
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, 2)           # background + "product"
    return model


def tile_grid(h: int, w: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles (x0, y0, x1, y1) covering an (h, w) image; one tile when the image fits."""
    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        step = max(1, int(tile * (1 - overlap)))
        s = list(range(0, n - tile, step)) + [n - tile]
        return sorted(set(s))
    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in starts(h) for x in starts(w)]


def merge_tile_detections(parts: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int] | None]],
                          img_w: int, img_h: int, edge_margin: float, nms_iou: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge per-tile detections (already in image coordinates). ``None`` tile = full-image pass (no edge filter)."""
    boxes_l, scores_l = [], []
    for b, s, t in parts:
        if len(b) == 0:
            continue
        if t is not None and edge_margin > 0:
            x0, y0, x1, y1 = t
            bad = np.zeros(len(b), dtype=bool)
            if x0 > 0:
                bad |= b[:, 0] < x0 + edge_margin
            if y0 > 0:
                bad |= b[:, 1] < y0 + edge_margin
            if x1 < img_w:
                bad |= b[:, 2] > x1 - edge_margin
            if y1 < img_h:
                bad |= b[:, 3] > y1 - edge_margin
            b, s = b[~bad], s[~bad]
        boxes_l.append(b)
        scores_l.append(s)
    if not boxes_l:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    boxes, scores = np.concatenate(boxes_l), np.concatenate(scores_l)
    keep = nms(boxes, scores, nms_iou)
    return boxes[keep].astype(np.float32), scores[keep].astype(np.float32)


class TorchDetector:
    name = "faster_rcnn"

    def __init__(self, cfg: Cfg, checkpoint: str | Path | None = None, device: str = "auto"):
        import torch
        self.cfg = cfg
        self.device = pick_device(device)
        # A full checkpoint contains the trained backbone and head; do not fetch
        # ImageNet/COCO weights just to overwrite them immediately afterward.
        model_cfg = Cfg(cfg.detector.to_dict())
        if checkpoint:
            model_cfg.weights = "none"
        self.model = build_model(model_cfg)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.to(self.device).eval()
        self.use_amp = self.device.type == "cuda"

    @staticmethod
    def _to_tensor(img: np.ndarray):
        import torch
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)

    def _run(self, imgs: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        import torch
        out = []
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=self.use_amp):
            for i in range(0, len(imgs), 4):                              # at most 4 tiles per forward pass
                batch = [self._to_tensor(im).to(self.device) for im in imgs[i:i + 4]]
                for r in self.model(batch):
                    out.append((r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy()))
        return out

    def detect(self, img_rgb: np.ndarray, score_thr: float | None = None, tiling: bool | None = None):
        cfg = self.cfg
        thr = float(cfg.inference.score_thr if score_thr is None else score_thr)
        tc = cfg.inference.tiling
        use_tiles = tc.enabled if tiling is None else tiling
        h, w = img_rgb.shape[:2]
        tiles = tile_grid(h, w, int(tc.tile), float(tc.overlap)) if use_tiles else []
        if not use_tiles or len(tiles) == 1:
            (b, s), = self._run([img_rgb])
            keep = s >= thr
            return b[keep], s[keep]
        parts = []
        results = self._run([img_rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles])
        for (b, s), (x0, y0, x1, y1) in zip(results, tiles):
            b = b.copy()
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            parts.append((b, s, (x0, y0, x1, y1)))
        if tc.also_full_image:
            (b, s), = self._run([img_rgb])
            parts.append((b, s, None))
        boxes, scores = merge_tile_detections(parts, w, h, float(tc.edge_margin), float(cfg.inference.nms_iou))
        keep = scores >= thr
        return boxes[keep], scores[keep]


class OracleDetector:
    """Returns given ground-truth boxes (score 1). Used for upper-bound / unit tests, never for reported results."""
    name = "oracle"

    def __init__(self, boxes: np.ndarray):
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    def detect(self, img_rgb=None, score_thr=None, tiling=None):
        return self.boxes.copy(), np.ones(len(self.boxes), np.float32)
