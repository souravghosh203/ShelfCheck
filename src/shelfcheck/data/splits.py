"""Fixed, seeded, hash-verified splits (requirement C4).

``make_splits`` draws every list once from the seed in the config and writes it to ``splits/``, together with a
``SHA256SUMS.txt`` file (same format as ``sha256sum``). Commit the folder BEFORE any tuning; every evaluation
script calls ``verify_splits`` first and refuses to run when a list was changed afterwards.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np

from ..config import Cfg, resolve
from ..utils import write_json
from .common import read_list, sha256_file, write_list
from .gallery import scan_gallery, split_open_set
from .gp180 import scan_gp180
from .sku110k import official_list

SPLIT_FILES = ["sku110k_train.txt", "sku110k_val.txt", "sku110k_test.txt", "gp180_val.txt", "gp180_test.txt",
               "gallery_known.txt", "gallery_unknown.txt"]


def _subset(names: list[str], n: int, seed: int, salt: str) -> list[str]:
    n = min(n, len(names))
    rng = np.random.default_rng([seed, sum(map(ord, salt))])
    idx = rng.choice(len(names), size=n, replace=False)
    return sorted(names[i] for i in idx)


def make_splits(cfg: Cfg, out_dir: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir else resolve(cfg, "splits_dir")
    seed, sp = cfg.seed, cfg.splits
    lists: dict[str, list[str]] = {}

    sku_root = resolve(cfg, "sku110k_root")
    lists["sku110k_train.txt"] = _subset(official_list(sku_root, "train"), sp.sku110k_train_images, seed, "sku-train")
    lists["sku110k_val.txt"] = _subset(official_list(sku_root, "val"), sp.sku110k_val_images, seed, "sku-val")
    lists["sku110k_test.txt"] = _subset(official_list(sku_root, "test"), sp.sku110k_test_images, seed, "sku-test")

    items = scan_gp180(resolve(cfg, "gp_root"), resolve(cfg, "gp180_root"))
    ids = [it.image_id for it in items]
    need = sp.gp180_val_images + sp.gp180_test_images
    if len(ids) < need:
        raise RuntimeError(f"GP-180 has {len(ids)} annotated images, config wants {need} (val+test)")
    rng = np.random.default_rng([seed, 180])
    perm = rng.permutation(len(ids))
    lists["gp180_val.txt"] = sorted(ids[i] for i in perm[: sp.gp180_val_images])
    lists["gp180_test.txt"] = sorted(ids[i] for i in perm[sp.gp180_val_images: need])

    gallery = scan_gallery(Path(resolve(cfg, "gp_root")) / "Training", cfg.gallery.skip_regex,
                           tuple(cfg.gallery.image_extensions))
    known, unknown = split_open_set([g.sku_id for g in gallery], sp.openset_unknown_fraction, sp.openset_seed)
    lists["gallery_known.txt"], lists["gallery_unknown.txt"] = known, unknown

    for name, items_ in lists.items():
        write_list(out / name, items_)
    hashes = {name: sha256_file(out / name) for name in SPLIT_FILES}
    with open(out / "SHA256SUMS.txt", "w") as f:
        for name in SPLIT_FILES:
            f.write(f"{hashes[name]}  {name}\n")
    manifest = {"created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "seed": seed, "openset_seed": sp.openset_seed,
                "counts": {k: len(v) for k, v in lists.items()}, "sha256": hashes}
    write_json(out / "split_manifest.json", manifest)
    return manifest


def verify_splits(cfg: Cfg | None = None, splits_dir: Path | None = None, raise_on_error: bool = True) -> bool:
    d = Path(splits_dir) if splits_dir else resolve(cfg, "splits_dir")
    sums = d / "SHA256SUMS.txt"
    if not sums.exists():
        msg = f"{sums} missing: run scripts/make_splits.py first"
        if raise_on_error:
            raise FileNotFoundError(msg)
        return False
    ok = True
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip()
        p = d / name
        if not p.exists() or sha256_file(p) != digest:
            ok = False
            if raise_on_error:
                raise RuntimeError(f"split file {name} does not match SHA256SUMS.txt - it was modified after the splits "
                                   f"were frozen (requirement C4). Restore it from git or re-freeze deliberately.")
    return ok


def load_split(cfg: Cfg, name: str, verify: bool = True) -> list[str]:
    if verify:
        verify_splits(cfg)
    return read_list(resolve(cfg, "splits_dir") / name)
