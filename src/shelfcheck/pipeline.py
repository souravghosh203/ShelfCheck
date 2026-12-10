"""End-to-end audit: detect facings -> recognise SKUs (retrieval) -> open-set rejection -> rows -> planogram alignment."""
from __future__ import annotations

import numpy as np

from .config import Cfg
from .data.common import UNKNOWN
from .geometry import crop_with_pad
from .planogram import Planogram
from .recognition import OpenSetDecider, Recognizer
from .shelf.compliance import Facing, ShelfReport, check_compliance
from .utils import Timer


def threshold_for(cfg: Cfg, recognizer_name: str) -> float:
    th = cfg.openset.thresholds
    return float(th.get(recognizer_name, cfg.openset.default_threshold))


class ShelfPipeline:
    def __init__(self, cfg: Cfg, detector, recognizer: Recognizer, threshold: float | None = None):
        self.cfg, self.detector, self.recognizer = cfg, detector, recognizer
        self.decider = OpenSetDecider(threshold if threshold is not None else threshold_for(cfg, recognizer.name))

    def recognise(self, img: np.ndarray, boxes: np.ndarray, det_scores: np.ndarray) -> list[Facing]:
        rc = self.cfg.recognition
        crops = [crop_with_pad(img, b, float(rc.crop_pad)) for b in boxes]
        matches = self.recognizer.top_k(crops, int(rc.top_k)) if crops else []
        facings = []
        for i, (b, s, ms) in enumerate(zip(boxes, det_scores, matches)):
            label, score = self.decider.decide(ms)
            facings.append(Facing(idx=i, box=[float(v) for v in b], det_score=float(s), matches=ms, label=label, score=score))
        return facings

    def run(self, img: np.ndarray, planogram: Planogram | None = None, boxes: np.ndarray | None = None,
            det_scores: np.ndarray | None = None, image_name: str = "") -> ShelfReport:
        timing: dict[str, float] = {}
        with Timer() as t:
            if boxes is None:
                boxes, det_scores = self.detector.detect(img)
            elif det_scores is None:
                det_scores = np.ones(len(boxes), np.float32)
        timing["detect_ms"] = t.ms
        with Timer() as t:
            facings = self.recognise(img, np.asarray(boxes).reshape(-1, 4), np.asarray(det_scores))
        timing["recognise_ms"] = t.ms
        with Timer(sync=False) as t:
            rep = check_compliance(facings, planogram, self.cfg, image_name, img.shape[1], img.shape[0])
        timing["structure_ms"] = t.ms
        timing["total_ms"] = sum(timing.values())
        rep.timing_ms = timing
        rep.meta = {"recognizer": self.recognizer.name, "open_set_threshold": self.decider.threshold,
                    "detector": getattr(self.detector, "name", "?"), "n_facings": len(facings),
                    "n_unknown": sum(f.label == UNKNOWN for f in facings)}
        return rep
