"""Image-embedding backbones for retrieval: (b) CNN, (c) ViT self-supervised / vision-language, plus a classical
hand-crafted global descriptor used as a no-learning baseline (requirement C5).

All backbones expose ``embed(list_of_RGB_crops) -> (N, D) float32`` with L2-normalised rows, so cosine similarity
is a plain dot product. Crops are padded to a square with neutral grey (keeps the aspect ratio of tall packages)
and resized to the model input size - the same preprocessing is used for studio images and shelf crops.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Cfg
from ..utils import pick_device

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def pad_square_resize(img: np.ndarray, size: int, fill: int = 127) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=(fill, fill, fill))
    interp = cv2.INTER_AREA if s > size else cv2.INTER_LINEAR
    return cv2.resize(sq, (size, size), interpolation=interp)


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Backbone:
    name = "backbone"
    dim = 0
    pretrained = True

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def descriptor(self) -> dict:
        return {"name": self.name, "dim": self.dim, "pretrained": self.pretrained}


class TorchBackbone(Backbone):
    mean_std = IMAGENET
    batch_size = 64

    def __init__(self, input_size: int = 224, device: str = "auto"):
        self.input_size = input_size
        self.device = pick_device(device)

    def _prepare(self, crops: list[np.ndarray]):
        import torch
        arr = np.stack([pad_square_resize(c, self.input_size) for c in crops]).astype(np.float32) / 255.0
        mean, std = (np.asarray(v, np.float32).reshape(1, 1, 1, 3) for v in self.mean_std)
        arr = (arr - mean) / std
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()

    def _forward(self, x):                                # (B,3,H,W) tensor on device -> (B,D) tensor
        raise NotImplementedError

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        import torch
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        out = []
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            for i in range(0, len(crops), self.batch_size):
                x = self._prepare(crops[i:i + self.batch_size]).to(self.device)
                out.append(self._forward(x).float().cpu().numpy())
        return l2norm(np.concatenate(out))


class ResNetBackbone(TorchBackbone):
    def __init__(self, arch: str = "resnet50", pretrained: bool = True, input_size: int = 224, device: str = "auto", **_):
        super().__init__(input_size, device)
        import torch
        import torchvision
        ctor = getattr(torchvision.models, arch)
        weights = None
        if pretrained:
            weights = getattr(torchvision.models, {"resnet50": "ResNet50_Weights", "resnet18": "ResNet18_Weights",
                                                   "resnet101": "ResNet101_Weights"}[arch]).DEFAULT
        m = ctor(weights=weights)
        self.dim = m.fc.in_features
        m.fc = torch.nn.Identity()
        self.model = m.eval().to(self.device)
        self.name, self.pretrained = arch, bool(pretrained)

    def _forward(self, x):
        return self.model(x)


class DinoV2Backbone(TorchBackbone):
    """DINOv2 (Oquab et al., 2023) self-supervised ViT. Pooling: CLS token, mean of patch tokens, or both."""

    def __init__(self, model_name: str = "facebook/dinov2-small", pretrained: bool = True, input_size: int = 224,
                 pool: str = "cls_mean", device: str = "auto", tiny: bool = False, **_):
        super().__init__(input_size, device)
        from transformers import Dinov2Config, Dinov2Model
        if tiny or not pretrained:                          # random weights: ONLY for unit tests / smoke tests
            cfg = Dinov2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=input_size,
                               patch_size=14)
            self.model = Dinov2Model(cfg)
        else:
            self.model = Dinov2Model.from_pretrained(model_name)
        self.model = self.model.eval().to(self.device)
        self.pool = pool
        h = self.model.config.hidden_size
        self.dim = 2 * h if pool == "cls_mean" else h
        self.name, self.pretrained = ("dinov2-" + model_name.split("-")[-1]) if pretrained and not tiny else "dinov2-random", pretrained and not tiny

    def _forward(self, x):
        import torch
        hs = self.model(pixel_values=x).last_hidden_state
        cls, patch = hs[:, 0], hs[:, 1:].mean(dim=1)
        if self.pool == "cls":
            return cls
        if self.pool == "mean":
            return patch
        return torch.cat([torch.nn.functional.normalize(cls, dim=-1), torch.nn.functional.normalize(patch, dim=-1)], dim=-1)


class ClipBackbone(TorchBackbone):
    """CLIP image tower (Radford et al., 2021) -> projected image embedding."""
    mean_std = CLIP

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", pretrained: bool = True, input_size: int = 224,
                 device: str = "auto", tiny: bool = False, **_):
        super().__init__(input_size, device)
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        if tiny or not pretrained:
            cfg = CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                                   image_size=input_size, patch_size=32, projection_dim=64)
            self.model = CLIPVisionModelWithProjection(cfg)
        else:
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self.model = self.model.eval().to(self.device)
        self.dim = self.model.config.projection_dim
        self.name, self.pretrained = ("clip-" + model_name.split("clip-")[-1]) if pretrained and not tiny else "clip-random", pretrained and not tiny

    def _forward(self, x):
        return self.model(pixel_values=x).image_embeds


class HandcraftedBackbone(Backbone):
    """Classical global descriptor: 3x2 spatial grid of HSV colour histograms + HOG. No learning, no weights."""
    name = "handcrafted"

    def __init__(self, **_):
        self.hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
        self.dim = 3 * 2 * (8 * 4 * 4) + 3780
        self.pretrained = False

    def _one(self, rgb: np.ndarray) -> np.ndarray:
        img = cv2.resize(rgb, (64, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        feats = []
        for r in range(3):
            for c in range(2):
                cell = hsv[r * 43:(r + 1) * 43 if r < 2 else 128, c * 32:(c + 1) * 32]
                h = cv2.calcHist([cell], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                feats.append(h / max(h.sum(), 1e-6))
        hist = np.sqrt(np.concatenate(feats))
        hog = self.hog.compute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)).ravel()
        hist /= max(np.linalg.norm(hist), 1e-9)
        hog /= max(np.linalg.norm(hog), 1e-9)
        return np.concatenate([hist, hog]).astype(np.float32)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        return l2norm(np.stack([self._one(c) for c in crops]))


def build_backbone(cfg: Cfg, name: str, device: str = "auto") -> Backbone:
    bc = dict(cfg.recognition.backbones[name])
    if name == "handcrafted":
        return HandcraftedBackbone()
    if name.startswith("resnet"):
        return ResNetBackbone(device=device, **bc)
    if name.startswith("dinov2"):
        return DinoV2Backbone(device=device, **bc)
    if name.startswith("clip"):
        return ClipBackbone(device=device, **bc)
    raise ValueError(f"unknown backbone {name!r}")
