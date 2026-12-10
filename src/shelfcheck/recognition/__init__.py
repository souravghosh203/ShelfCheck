"""SKU recognition by retrieval: local features, CNN embeddings, ViT embeddings, optional geometric re-ranking."""
from __future__ import annotations

from pathlib import Path

from ..config import Cfg, resolve
from .backbones import build_backbone
from .base import Match, Recognizer
from .embedding import EmbeddingRecognizer
from .local import LocalFeatureRecognizer
from .openset import OpenSetDecider, choose_threshold
from .rerank import RerankedRecognizer

RECOGNIZERS = ["sift", "orb", "handcrafted", "resnet50", "dinov2", "clip", "dinov2+rerank", "clip+rerank"]
__all__ = ["Match", "Recognizer", "OpenSetDecider", "choose_threshold", "build_recognizer", "load_recognizer",
           "index_path", "RECOGNIZERS"]


def index_path(cfg: Cfg, name: str) -> Path:
    return resolve(cfg, "index_dir") / name.replace("+", "_")


def _aug(cfg: Cfg) -> tuple[int, bool]:
    return int(cfg.recognition.augment.n_views), bool(cfg.recognition.augment.enabled)


def build_recognizer(cfg: Cfg, name: str | None = None, device: str = "auto") -> Recognizer:
    """Create an EMPTY recogniser (call ``.build(items)`` to fill it, or use ``load_recognizer``)."""
    name = name or cfg.recognition.active
    n_views, aug = _aug(cfg)
    if name in ("sift", "orb"):
        return LocalFeatureRecognizer({**cfg.recognition.local.to_dict(), "descriptor": name})
    if name.endswith("+rerank"):
        base = build_recognizer(cfg, name[:-len("+rerank")], device)
        rc = cfg.recognition.rerank
        local = LocalFeatureRecognizer(cfg.recognition.local)
        return RerankedRecognizer(base, local, rc.topn, rc.weight, rc.inlier_saturation)
    bb = build_backbone(cfg, name, device)
    return EmbeddingRecognizer(bb, n_views=n_views, augment=aug, seed=cfg.seed, name=name)


def load_recognizer(cfg: Cfg, name: str | None = None, device: str = "auto", directory: Path | None = None) -> Recognizer:
    """Load a saved index (built with scripts/build_index.py)."""
    name = name or cfg.recognition.active
    d = Path(directory) if directory else index_path(cfg, name)
    if name in ("sift", "orb"):
        return LocalFeatureRecognizer.load(d, {**cfg.recognition.local.to_dict(), "descriptor": name})
    if name.endswith("+rerank"):
        base_name = name[:-len("+rerank")]
        base = EmbeddingRecognizer.load(d / "embedding", build_backbone(cfg, base_name, device))
        local = LocalFeatureRecognizer.load(d / "local", cfg.recognition.local)
        rc = cfg.recognition.rerank
        return RerankedRecognizer(base, local, rc.topn, rc.weight, rc.inlier_saturation)
    return EmbeddingRecognizer.load(d, build_backbone(cfg, name, device))
