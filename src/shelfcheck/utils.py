"""Seeding, timing, hardware reporting and small I/O helpers."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("shelfcheck")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rng_for(seed: int, *salt: Any) -> np.random.Generator:
    """Independent, reproducible generator derived from a seed and arbitrary salt values."""
    import hashlib
    h = hashlib.sha256(("|".join(map(str, (seed, *salt)))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def sync_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class Timer:
    """Context manager: wall-clock milliseconds, with CUDA synchronisation so GPU work is included."""

    def __init__(self, sync: bool = True):
        self.sync, self.ms = sync, 0.0

    def __enter__(self):
        if self.sync:
            sync_cuda()
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync:
            sync_cuda()
        self.ms = (time.perf_counter() - self._t) * 1000.0


def latency_stats(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)),
            "median_ms": float(np.median(a)), "std_ms": float(a.std())}


def hardware_info() -> dict:
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version(),
                            "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        info["cpu"] = platform.processor()
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    for mod in ("torchvision", "cv2", "numpy", "transformers"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            pass
    return info


def read_json(path: str | os.PathLike) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serialisable: {type(o)}")

    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=default)


def pick_device(pref: str = "auto"):
    import torch
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)
