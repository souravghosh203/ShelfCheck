"""Fine-tune the class-agnostic detector on SKU-110K within the GPU-time budget (brief: <= 2 GPU-hours).

The loop measures cumulative *training* wall-clock (CUDA-synchronised) and stops cleanly when
``train.max_gpu_minutes`` is reached, writes ``last.pt`` every epoch and ``best.pt`` by validation AP@0.5
(validation images only - the test split is never touched here), and records everything the report needs
(GPU model, minutes used, loss curve) in ``train_log.json``.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from ..config import Cfg, resolve
from ..data.sku110k import SKU110KDataset
from ..data.splits import load_split
from ..eval.det_metrics import ap_at_iou
from ..utils import hardware_info, log, pick_device, seed_everything, sync_cuda, write_json
from .detector import TorchDetector, build_model


def _collate(batch):
    return tuple(zip(*batch))


def validate(cfg: Cfg, model, device, names: list[str], max_images: int) -> float:
    ds = SKU110KDataset(resolve(cfg, "sku110k_root"), "val", names[:max_images], max_side=int(cfg.train.max_side))
    det = TorchDetector.__new__(TorchDetector)          # reuse the inference code with the in-memory model
    det.cfg, det.device, det.model, det.use_amp = cfg, device, model, device.type == "cuda"
    model.eval()
    dets, gts = [], []
    for i in range(len(ds)):
        img, boxes, _ = ds.load(i)
        b, s = det.detect(img, score_thr=0.05, tiling=False)
        dets.append((b, s))
        gts.append(boxes)
    return ap_at_iou(dets, gts, 0.5, int(cfg.eval.max_dets))["ap"]


def train(cfg: Cfg, run_name: str = "detector", resume: bool = True, max_iters: int | None = None) -> Path:
    import torch
    from torch.utils.data import DataLoader

    seed_everything(cfg.seed)
    device = pick_device()
    out = resolve(cfg, "runs_dir") / run_name
    out.mkdir(parents=True, exist_ok=True)

    names = load_split(cfg, "sku110k_train.txt")
    val_names = load_split(cfg, "sku110k_val.txt", verify=False)
    tc = cfg.train
    ds = SKU110KDataset(resolve(cfg, "sku110k_root"), "train", names, max_side=int(tc.max_side), train=True,
                        hflip=bool(tc.hflip), color_jitter=float(tc.color_jitter), seed=cfg.seed)
    g = torch.Generator()
    g.manual_seed(int(cfg.seed))
    loader = DataLoader(ds, batch_size=int(tc.batch_size), shuffle=True, num_workers=int(tc.num_workers),
                        collate_fn=_collate, drop_last=True, generator=g, persistent_workers=int(tc.num_workers) > 0)

    model = build_model(cfg.detector).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=float(tc.lr), momentum=float(tc.momentum), weight_decay=float(tc.weight_decay))
    total_iters = int(tc.epochs) * len(loader)
    if max_iters:
        total_iters = min(total_iters, max_iters)

    def lr_at(it: int) -> float:
        if it < tc.warmup_iters:
            return float(tc.lr) * (0.001 + 0.999 * it / max(1, tc.warmup_iters))
        prog = (it - tc.warmup_iters) / max(1, total_iters - tc.warmup_iters)
        return float(tc.lr) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    scaler = torch.amp.GradScaler("cuda", enabled=bool(tc.amp) and device.type == "cuda")
    log_path, state_path = out / "train_log.json", out / "last.pt"
    history, it, gpu_s, best_ap, epoch0 = [], 0, 0.0, -1.0, 0
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        it, gpu_s, best_ap, epoch0, history = st["iter"], st["gpu_seconds"], st["best_ap"], st["epoch"], st["history"]
        log.info("resumed from %s at iter %d (%.1f GPU-min used)", state_path, it, gpu_s / 60)

    budget_s = float(tc.max_gpu_minutes) * 60
    stopped_by = "completed"
    log.info("training %d images, %d iters/epoch, budget %.0f min on %s", len(ds), len(loader), budget_s / 60, device)

    def checkpoint(ep: int, tag: str = "last") -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "gpu_seconds": gpu_s,
                    "best_ap": best_ap, "epoch": ep, "history": history, "cfg": cfg.detector.to_dict()},
                   out / f"{tag}.pt")

    for epoch in range(epoch0, int(tc.epochs)):
        model.train()
        for images, targets in loader:
            if it >= total_iters:
                break
            for gp in opt.param_groups:
                gp["lr"] = lr_at(it)
            sync_cuda()
            t0 = time.perf_counter()
            images = [im.to(device, non_blocking=True) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, enabled=bool(tc.amp) and device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                log.warning("non-finite loss at iter %d, skipping batch", it)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, float(tc.grad_clip))
            scaler.step(opt)
            scaler.update()
            sync_cuda()
            gpu_s += time.perf_counter() - t0
            it += 1
            if it % int(tc.log_every) == 0:
                rec = {"iter": it, "epoch": epoch, "loss": float(loss.detach()), "lr": lr_at(it), "gpu_minutes": gpu_s / 60,
                       **{k: float(v.detach()) for k, v in losses.items()}}
                history.append(rec)
                log.info("it %d ep %d loss %.3f lr %.4f (%.1f GPU-min)", it, epoch, rec["loss"], rec["lr"], gpu_s / 60)
            if gpu_s >= budget_s:
                stopped_by = "gpu_budget"
                log.warning("GPU budget of %.0f min reached - stopping (requirement C3)", budget_s / 60)
                break
        ap = validate(cfg, model, device, val_names, int(tc.val_images_per_epoch))
        history.append({"epoch": epoch, "val_ap50": ap, "iter": it, "gpu_minutes": gpu_s / 60})
        log.info("epoch %d: val AP@0.5 = %.4f", epoch, ap)
        if ap > best_ap:
            best_ap = ap
            checkpoint(epoch + 1, "best")
        checkpoint(epoch + 1, "last")
        write_json(log_path, {"hardware": hardware_info(), "gpu_minutes_used": gpu_s / 60, "budget_minutes": budget_s / 60,
                              "stopped_by": stopped_by, "iterations": it, "best_val_ap50": best_ap,
                              "history": history, "detector_cfg": cfg.detector.to_dict(), "train_cfg": cfg.train.to_dict()})
        if stopped_by == "gpu_budget" or it >= total_iters:
            break
    return out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
