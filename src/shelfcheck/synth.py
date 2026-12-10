"""Procedural synthetic retail data in the SAME on-disk formats as the real datasets.

Purpose: smoke-test every script of the pipeline (split hashing, detector training, indexing, evaluation, demo) on a
machine without the real datasets or a GPU. Numbers measured on this data say NOTHING about the acceptance
criteria A1-A6 - those must be measured on the real SKU-110K / GP-180 test splits (requirement C8).

Layout written under ``out_root``:
  Grocery_products/Training/<category>/<sku>.jpg           studio gallery (one image per product)
  Grocery_products/Testing/store{S}/images/store{S}_{I}.jpg shelf photos
  Planogram_Dataset/annotations/s{S}_{I}.csv               <sku>.jpg,x1,y1,x2,y2
  Planogram_Dataset/planograms/s{S}_{I}.json               Tonioni-style graph (w/e/n/s links + objects)
  SKU110K_fixed/images/{train,val,test}_N.jpg + annotations/annotations_{split}.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

CATS = ["Food/Snacks", "Food/Drinks", "Food/Cereal", "Household/Soap", "Household/Paper"]
SYL = ["ba", "ko", "li", "ra", "mu", "to", "ne", "sa", "vi", "do", "fe", "gu", "ha", "zi", "pa", "ru"]


def _word(rng, n=2) -> str:
    return "".join(rng.choice(SYL) for _ in range(n)).upper()


def _hsv(rng, s=(0.5, 0.95), v=(0.55, 0.95)):
    h, s_, v_ = rng.uniform(0, 179), rng.uniform(*s) * 255, rng.uniform(*v) * 255
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s_, v_]]]), cv2.COLOR_HSV2RGB)[0, 0])


def make_product(rng: np.random.Generator, idx: int, variant_of: dict | None = None) -> dict:
    """One studio image (RGB, white margin) plus metadata. A *variant* copies the design and changes only a small band."""
    if variant_of is None:
        w, h = int(rng.integers(120, 230)), int(rng.integers(210, 380))
        spec = {"w": w, "h": h, "bg": _hsv(rng), "band": _hsv(rng), "band2": _hsv(rng), "emb": _hsv(rng),
                "brand": _word(rng, 2), "flavor": _word(rng, 2), "shape": int(rng.integers(0, 3)),
                "stripes": int(rng.integers(0, 4)), "seed": int(rng.integers(0, 1 << 30)),
                "cat": CATS[int(rng.integers(len(CATS)))]}
    else:
        spec = dict(variant_of["spec"])
        spec["band2"] = _hsv(rng)
        spec["flavor"] = _word(rng, 2)
        spec["variant_of"] = variant_of["sku"]
    w, h = spec["w"], spec["h"]
    r2 = np.random.default_rng(spec["seed"])
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = spec["bg"]
    band_h = int(h * 0.22)
    img[:band_h] = spec["band"]
    img[h - int(h * 0.16):] = spec["band2"]
    for _ in range(spec["stripes"]):
        y = int(r2.integers(band_h, h - int(h * 0.16)))
        cv2.line(img, (0, y), (w, y + int(r2.integers(-20, 20))), _hsv(r2), int(r2.integers(2, 6)))
    cx, cy, rad = w // 2, int(h * 0.5), int(min(w, h) * 0.28)
    if spec["shape"] == 0:
        cv2.circle(img, (cx, cy), rad, spec["emb"], -1)
        cv2.circle(img, (cx, cy), rad // 2, spec["bg"], 3)
    elif spec["shape"] == 1:
        cv2.rectangle(img, (cx - rad, cy - rad), (cx + rad, cy + rad), spec["emb"], -1)
        cv2.line(img, (cx - rad, cy - rad), (cx + rad, cy + rad), spec["bg"], 4)
    else:
        cv2.fillPoly(img, [np.int32([[cx, cy - rad], [cx + rad, cy + rad], [cx - rad, cy + rad]])], spec["emb"])
    for _ in range(28):                                              # texture: small marks give keypoints
        x, y = int(r2.integers(2, w - 8)), int(r2.integers(band_h, h - int(h * 0.16)))
        cv2.rectangle(img, (x, y), (x + int(r2.integers(3, 10)), y + int(r2.integers(2, 7))), _hsv(r2), -1)
    fs = max(0.5, w / 120)
    cv2.putText(img, spec["brand"], (8, int(band_h * 0.72)), cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, spec["flavor"], (8, h - int(h * 0.05)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (30, 30, 30), 2)
    m = max(4, int(0.04 * w))
    studio = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=(250, 250, 250))
    sku = f"{spec['cat']}/p{idx:03d}_{spec['brand'].lower()}{'_' + spec['flavor'].lower() if variant_of else ''}"
    return {"sku": sku, "spec": spec, "studio": studio, "aspect": w / h}


def make_products(rng, n: int, variant_frac: float = 0.12) -> list[dict]:
    prods: list[dict] = []
    for i in range(n):
        if prods and rng.random() < variant_frac:
            prods.append(make_product(rng, i, variant_of=prods[int(rng.integers(len(prods)))]))
        else:
            prods.append(make_product(rng, i))
    return prods


def render_shelf(rng: np.random.Generator, products: list[dict], W: int = 1100, H: int = 800, n_rows: int | None = None,
                 slant_deg: float | None = None, repeat_p: float = 0.35):
    """Return (image RGB, rows of product indices, boxes per row (xyxy lists))."""
    n_rows = n_rows or int(rng.integers(3, 5))
    wall = np.zeros((H, W, 3), np.float32)
    wall[:] = np.array([200, 196, 188], np.float32) * rng.uniform(0.85, 1.05)
    wall += np.linspace(-12, 12, W)[None, :, None]
    canvas = wall.astype(np.uint8)
    row_h = H / (n_rows + 0.25)
    rows_idx: list[list[int]] = []
    quads_rows: list[list[np.ndarray]] = []
    for r in range(n_rows):
        y_bot = int(row_h * (r + 1.0))
        cv2.rectangle(canvas, (0, y_bot), (W, y_bot + 12), (92, 72, 52), -1)
        cv2.rectangle(canvas, (0, y_bot + 12), (W, y_bot + 18), (60, 48, 36), -1)
        x, idxs, quads, prev = int(rng.integers(14, 30)), [], [], None
        while True:
            pi = prev if (prev is not None and rng.random() < repeat_p) else int(rng.integers(len(products)))
            p = products[pi]
            dh = row_h * rng.uniform(0.74, 0.93)
            dw = dh * p["aspect"]
            if x + dw > W - 14:
                break
            j = rng.uniform(-0.025, 0.025, size=(4, 2)) * np.array([dw, dh])
            quad = np.float32([[x, y_bot - dh], [x + dw, y_bot - dh], [x + dw, y_bot], [x, y_bot]]) + j.astype(np.float32)
            st = p["studio"]
            sh, sw = st.shape[:2]
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), quad)
            warped = cv2.warpPerspective(st, M, (W, H), flags=cv2.INTER_AREA)
            mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H))
            gain = rng.uniform(0.85, 1.08)
            warped = np.clip(warped.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            canvas[mask > 127] = warped[mask > 127]
            idxs.append(pi)
            quads.append(quad)
            prev = pi
            x += int(dw + rng.uniform(3, 13))
        rows_idx.append(idxs)
        quads_rows.append(quads)

    ang = float(rng.uniform(-5, 5) if slant_deg is None else slant_deg)
    rot = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    img = cv2.warpAffine(canvas, rot, (W, H), borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)                    # lighting gradient + a glare patch
    light = 1.0 + 0.10 * np.cos(xx / W * 3.1) - 0.08 * (yy / H)
    gx, gy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
    glare = 70 * np.exp(-(((xx - gx) / (0.1 * W)) ** 2 + ((yy - gy) / (0.08 * H)) ** 2)) * (rng.random() < 0.5)
    img = np.clip(img.astype(np.float32) * light[..., None] + glare[..., None], 0, 255)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    img = np.clip(img + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)

    boxes_rows = []
    for quads in quads_rows:
        brow = []
        for q in quads:
            pts = cv2.transform(q[None], rot)[0]
            x1, y1 = np.clip(pts.min(axis=0), 0, [W, H])
            x2, y2 = np.clip(pts.max(axis=0), 0, [W, H])
            brow.append([float(x1), float(y1), float(x2), float(y2)])
        boxes_rows.append(brow)
    return img, rows_idx, boxes_rows


def tonioni_planogram(rows_skus: list[list[str]], sizes: dict[str, tuple[float, float]]) -> dict:
    """Planogram graph in the GP-180 (Tonioni) JSON layout: nodes with w/e/n/s neighbours + a list of objects."""
    skus = sorted({s for r in rows_skus for s in r})
    obj_idx = {s: i for i, s in enumerate(skus)}
    objects = [{"width": sizes[s][0], "height": sizes[s][1], "img_path": s + ".jpg"} for s in skus]
    node_id, graph = {}, []
    for r, row in enumerate(rows_skus):
        for c, _ in enumerate(row):
            node_id[(r, c)] = len(node_id)
    for r, row in enumerate(rows_skus):
        for c, s in enumerate(row):
            graph.append({"ogg": obj_idx[s],
                          "w": node_id.get((r, c - 1), -1), "e": node_id.get((r, c + 1), -1),
                          "n": node_id.get((r - 1, c), -1), "s": node_id.get((r + 1, c), -1)})
    return {"graph": graph, "objects": objects}


def build_dataset(out_root: str | Path, n_products: int = 60, n_gp180: int = 24, sku_counts: dict | None = None,
                  seed: int = 0, size: tuple[int, int] = (1000, 720)) -> dict:
    out = Path(out_root)
    sku_counts = sku_counts or {"train": 36, "val": 8, "test": 16}
    rng = np.random.default_rng(seed)
    W, H = size
    products = make_products(rng, n_products)

    gp = out / "Grocery_products"
    for p in products:                                               # gallery
        d = gp / "Training" / Path(p["sku"]).parent
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(gp / "Training" / (p["sku"] + ".jpg")), cv2.cvtColor(p["studio"], cv2.COLOR_RGB2BGR))
    (gp / "Training" / "Background").mkdir(parents=True, exist_ok=True)       # must be skipped by the scanner
    cv2.imwrite(str(gp / "Training" / "Background" / "bg.jpg"), np.full((40, 40, 3), 128, np.uint8))

    pl = out / "Planogram_Dataset"
    (pl / "annotations").mkdir(parents=True, exist_ok=True)
    (pl / "planograms").mkdir(parents=True, exist_ok=True)
    sizes = {p["sku"]: (float(p["spec"]["w"]), float(p["spec"]["h"])) for p in products}
    for k in range(n_gp180):
        store, im = 1 + k % 3, 10 + k
        img, rows_idx, boxes_rows = render_shelf(rng, products, W, H)
        d = gp / "Testing" / f"store{store}" / "images"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"store{store}_{im}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows_skus = [[products[i]["sku"] for i in row] for row in rows_idx]
        with open(pl / "annotations" / f"s{store}_{im}.csv", "w", newline="") as f:
            w_ = csv.writer(f)
            for row, brow in zip(rows_skus, boxes_rows):
                for sku, b in zip(row, brow):
                    w_.writerow([sku + ".jpg", *[int(round(v)) for v in b]])
        with open(pl / "planograms" / f"s{store}_{im}.json", "w") as f:
            json.dump(tonioni_planogram(rows_skus, sizes), f)

    sk = out / "SKU110K_fixed"
    (sk / "images").mkdir(parents=True, exist_ok=True)
    (sk / "annotations").mkdir(parents=True, exist_ok=True)
    for split, n in sku_counts.items():
        pool = make_products(rng, 40)                                 # different products: the detector is class-agnostic
        with open(sk / "annotations" / f"annotations_{split}.csv", "w", newline="") as f:
            w_ = csv.writer(f)
            for i in range(n):
                name = f"{split}_{i}.jpg"
                img, _, boxes_rows = render_shelf(rng, pool, W, H)
                cv2.imwrite(str(sk / "images" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                for brow in boxes_rows:
                    for b in brow:
                        w_.writerow([name, *[int(round(v)) for v in b], "object", W, H])
    return {"products": len(products), "gp180_images": n_gp180, "sku110k": sku_counts, "root": str(out)}
