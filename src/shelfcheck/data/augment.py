"""Synthetic augmentations that bridge the studio-to-shelf domain gap (blur, colour jitter, perspective, glare ...).

The project constraint is that the ONLY reference data per product is its single studio image plus synthetic
augmentations of it - this module produces those augmentations. Everything works on RGB uint8 arrays and takes an
explicit numpy Generator, so the same seed always yields the same views.
"""
from __future__ import annotations

import cv2
import numpy as np


def perspective(img: np.ndarray, rng: np.random.Generator, max_shift: float = 0.08) -> np.ndarray:
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-max_shift, max_shift, size=(4, 2)) * np.float32([w, h])
    dst = (src + jitter).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def colour_jitter(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    x = img.astype(np.float32)
    gains = 1.0 + rng.uniform(-0.12, 0.12, size=3) * strength           # colour-temperature shift
    x *= gains
    contrast = 1.0 + rng.uniform(-0.25, 0.25) * strength
    bright = rng.uniform(-25, 25) * strength
    mean = x.mean()
    x = (x - mean) * contrast + mean + bright
    gray = x.mean(axis=2, keepdims=True)
    sat = 1.0 + rng.uniform(-0.3, 0.3) * strength
    x = gray + (x - gray) * sat
    return np.clip(x, 0, 255).astype(np.uint8)


def glare(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Soft specular highlight (blob or diagonal band), as caused by shelf lighting on shiny packaging."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.5:
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        sx, sy = rng.uniform(0.08, 0.3) * w, rng.uniform(0.08, 0.3) * h
        mask = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    else:
        theta = rng.uniform(0.3, 1.2)
        d = (xx * np.cos(theta) + yy * np.sin(theta)) / np.hypot(w, h)
        mask = np.exp(-(((d - rng.uniform(0.2, 0.8)) / rng.uniform(0.04, 0.12)) ** 2))
    strength = rng.uniform(0.35, 0.85)
    out = img.astype(np.float32) * (1 - strength * mask[..., None]) + 255.0 * strength * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.3:                                                # motion blur
        k = int(rng.integers(3, 9)) | 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        ang = rng.uniform(0, 180)
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        return cv2.filter2D(img, -1, kernel)
    sigma = rng.uniform(0.4, 2.2)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def degrade_resolution(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    f = rng.uniform(0.25, 0.6)
    small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def noise_and_jpeg(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32) + rng.normal(0, rng.uniform(1.0, 6.0), img.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    q = int(rng.integers(40, 90))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok else x


def random_crop_margin(img: np.ndarray, rng: np.random.Generator, max_frac: float = 0.06) -> np.ndarray:
    h, w = img.shape[:2]
    l, r = (rng.uniform(0, max_frac, 2) * w).astype(int)
    t, b = (rng.uniform(0, max_frac, 2) * h).astype(int)
    return img[t:max(t + 4, h - b), l:max(l + 4, w - r)]


def random_view(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """One synthetic 'in-store' view of a studio image."""
    x = random_crop_margin(img, rng)
    x = perspective(x, rng, 0.08 * strength)
    x = colour_jitter(x, rng, strength)
    if rng.random() < 0.5:
        x = glare(x, rng)
    if rng.random() < 0.6:
        x = degrade_resolution(x, rng)
    if rng.random() < 0.7:
        x = blur(x, rng)
    if rng.random() < 0.7:
        x = noise_and_jpeg(x, rng)
    return x


def make_views(img: np.ndarray, n_views: int, rng: np.random.Generator) -> list[np.ndarray]:
    """The studio image itself followed by ``n_views`` synthetic augmentations."""
    return [img] + [random_view(img, rng) for _ in range(n_views)]
