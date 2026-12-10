"""YAML configuration with attribute access, layered files and command-line overrides.

Layering (later wins):  default.yaml  <  tuned.yaml  <  --config overlay (+ its tuned file)  <  --set key=value
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """dict with attribute access; nested dicts are wrapped lazily."""

    def __getattr__(self, key: str) -> Any:
        try:
            v = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        if isinstance(v, dict) and not isinstance(v, Cfg):
            v = Cfg(v)
            self[key] = v
        return v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return copy.deepcopy({k: (v.to_dict() if isinstance(v, Cfg) else v) for k, v in self.items()})


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _set_path(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def tuned_path(config_path: str | os.PathLike | None) -> Path:
    """Where the validation-tuned values of a config live: tuned.yaml for default.yaml, <stem>.tuned.yaml otherwise."""
    p = Path(config_path) if config_path else REPO_ROOT / "configs" / "default.yaml"
    return p.parent / ("tuned.yaml" if p.name == "default.yaml" else f"{p.stem}.tuned.yaml")


def load_config(path: str | os.PathLike | None = None,
                extra: Iterable[str | os.PathLike] = (),
                overrides: Iterable[str] = (),
                use_tuned: bool = True) -> Cfg:
    """default.yaml  <  its tuned.yaml  <  ``path`` overlay  <  its tuned file  <  ``extra`` files  <  ``key=value`` overrides."""
    default = REPO_ROOT / "configs" / "default.yaml"
    with open(default) as f:
        data = yaml.safe_load(f) or {}
    layers = [tuned_path(default)] if use_tuned else []
    if path and Path(path).resolve() != default.resolve():
        layers.append(Path(path))
        if use_tuned:
            layers.append(tuned_path(path))
    layers += [Path(e) for e in extra]
    for layer in layers:
        if layer.exists():
            with open(layer) as f:
                _merge(data, yaml.safe_load(f) or {})
        elif layer in [Path(e) for e in extra] or (path and layer == Path(path)):
            raise FileNotFoundError(layer)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        k, v = item.split("=", 1)
        _set_path(data, k.strip(), yaml.safe_load(v))
    return Cfg(data)


def resolve(cfg: Cfg, key: str) -> Path:
    """Resolve a ``paths.*`` entry relative to the repository root (absolute paths are kept)."""
    p = Path(cfg.paths[key])
    return p if p.is_absolute() else REPO_ROOT / p


def add_common_args(parser) -> None:
    parser.add_argument("--config", default=None, help="path to a YAML config (default: configs/default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set recognition.active=clip (repeatable)")
    parser.add_argument("--no-tuned", action="store_true", help="ignore configs/tuned.yaml")


def cfg_from_args(args) -> Cfg:
    return load_config(args.config, overrides=args.overrides, use_tuned=not args.no_tuned)
