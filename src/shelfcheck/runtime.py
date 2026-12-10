"""Glue used by the scripts: load detector / recogniser / pipeline from the config."""
from __future__ import annotations

from pathlib import Path

from .config import Cfg, resolve
from .detection.classical import ClassicalDetector
from .pipeline import ShelfPipeline
from .recognition import build_recognizer, index_path, load_recognizer
from .recognition.base import Recognizer
from .utils import Timer, log


def default_detector_ckpt(cfg: Cfg) -> Path:
    runs = resolve(cfg, "runs_dir") / "detector"
    candidates = [runs / "best.pt", runs / "last.pt"]
    # Accept named experiment directories too (the provided T4 checkpoint lives here).
    candidates += sorted((resolve(cfg, "runs_dir")).glob("*/best.pt"))
    candidates += sorted((resolve(cfg, "runs_dir")).glob("*/last.pt"))
    return next((p for p in candidates if p.exists()), candidates[0])


def load_detector(cfg: Cfg, spec: str | None = None, device: str = "auto"):
    """``spec`` = path to a checkpoint, 'classical', or None (default checkpoint in runs/detector)."""
    if spec == "classical":
        return ClassicalDetector()
    from .detection.detector import TorchDetector
    ckpt = Path(spec) if spec else default_detector_ckpt(cfg)
    if not ckpt.exists():
        raise FileNotFoundError(f"detector checkpoint not found: {ckpt} (train it with scripts/train_detector.py, "
                                f"or pass --detector classical)")
    return TorchDetector(cfg, checkpoint=ckpt, device=device)


def get_recognizer(cfg: Cfg, name: str | None = None, device: str = "auto", gallery: str = "known",
                   rebuild: bool = False, save: bool = True, progress: bool = True) -> Recognizer:
    """Load the saved index of a recogniser, building (and saving) it from the gallery when it is missing."""
    from .eval.protocol import gallery_items
    name = name or cfg.recognition.active
    d = index_path(cfg, name)
    if not rebuild and d.exists() and any(d.iterdir()):
        log.info("loading %s index from %s", name, d)
        return load_recognizer(cfg, name, device, d)
    log.info("building %s index (%s gallery) ...", name, gallery)
    r = build_recognizer(cfg, name, device)
    with Timer(sync=False) as t:
        r.build(gallery_items(cfg, gallery), progress=progress)
    log.info("indexed %d products in %.1f s, %.1f MB", len(r.sku_ids()), t.ms / 1000, r.memory_bytes() / 1e6)
    if save:
        r.save(d)
    return r


def make_pipeline(cfg: Cfg, detector_spec: str | None = None, recognizer_name: str | None = None, device: str = "auto",
                  threshold: float | None = None, gallery: str = "known") -> ShelfPipeline:
    det = load_detector(cfg, detector_spec, device)
    rec = get_recognizer(cfg, recognizer_name, device, gallery)
    return ShelfPipeline(cfg, det, rec, threshold)
