"""Shared fixtures. A tiny synthetic dataset (same file formats as the real ones) is generated once per session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OVERLAY = """\
seed: 1337
paths:
  sku110k_root: {out}/SKU110K_fixed
  gp_root: {out}/Grocery_products
  gp180_root: {out}/Planogram_Dataset
  splits_dir: {out}/splits
  runs_dir: {out}/runs
  index_dir: {out}/index
  results_dir: {out}/results
splits:
  sku110k_train_images: 4
  sku110k_val_images: 2
  sku110k_test_images: 2
  gp180_val_images: 3
  gp180_test_images: 5
detector:
  arch: fasterrcnn_mobilenet_v3_large_fpn
  weights: none
inference:
  tiling: {{enabled: false}}
recognition:
  active: handcrafted
  augment: {{n_views: 2, enabled: true}}
"""


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from shelfcheck.synth import build_dataset
    out = tmp_path_factory.mktemp("synth")
    build_dataset(out, n_products=30, n_gp180=8, sku_counts={"train": 4, "val": 2, "test": 2}, seed=3, size=(800, 560))
    return out


@pytest.fixture(scope="session")
def cfg(synth_root, tmp_path_factory):
    from shelfcheck.config import load_config
    p = tmp_path_factory.mktemp("cfg") / "synth.yaml"
    p.write_text(OVERLAY.format(out=synth_root))
    return load_config(p, use_tuned=False)


@pytest.fixture(scope="session")
def frozen(cfg):
    from shelfcheck.data.splits import make_splits
    make_splits(cfg)
    return cfg
