"""Microaneurysm (MA) data: IDRiD and DDR → one index with FOV circle and MA list.

Analogy with the targets: there the bull radius R sets the scale, here the radius of the
fundus field of view (FOV). After scaling to R = R_NORM every MA has nearly the same size
in pixels whatever the camera resolution.

Usage:  python ma_data.py --idrid ~/datasets/idrid --ddr ~/datasets/ddr --out data/ma_index.json
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

R_NORM = 1200.0          # FOV radius after scaling, px


def find_fov(img):
    """FOV circle (cx, cy, R) of a fundus photo. The FOV may be cut at top/bottom,
    so R is taken from the horizontal extent of the bright region."""
    red = cv2.GaussianBlur(img[:, :, 2], (0, 0), 3)
    thr = max(15, 0.15 * float(np.percentile(red, 99)))
    m = (red > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        h, w = img.shape[:2]
        return w / 2, h / 2, min(h, w) / 2
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == i)
    x0, x1 = xs.min(), xs.max()
    R = (x1 - x0 + 1) / 2
    cx = (x0 + x1) / 2
    # vertical centre: middle row of the widest part
    cols = np.bincount(ys, minlength=img.shape[0])
    wide = np.nonzero(cols >= 0.97 * cols.max())[0]
    cy = float(wide.mean()) if len(wide) else img.shape[0] / 2
    return float(cx), float(cy), float(R)


def ma_list(mask):
    """Connected components of an MA mask: [[cx, cy, w, h, area], ...] in mask pixels."""
    m = (mask > 0).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    return [[round(float(cen[i][0]), 1), round(float(cen[i][1]), 1), int(st[i, 2]), int(st[i, 3]),
             int(st[i, 4])] for i in range(1, n)]


def idrid_items(root):
    root = Path(root)
    base = next(root.rglob("1. Original Images"))
    gt = next(root.rglob("2. All Segmentation Groundtruths"))
    out = []
    for split, folder in (("train", "a. Training Set"), ("test", "b. Testing Set")):
        for img in sorted((base / folder).glob("*.jpg")):
            mask = next((gt / folder).rglob(f"{img.stem}_MA.tif"), None)
            out.append({"id": f"idrid/{img.stem}", "ds": "idrid", "split": split,
                        "img": str(img), "mask": str(mask) if mask else None})
    return out


def ddr_items(root):
    root = Path(root) / "lesion_segmentation"
    out = []
    for split, ann in (("train", "train"), ("val", "val"), ("test", "tet")):
        for img in sorted((root / "images" / split).glob("*.jpg")):
            mask = root / "annotations" / ann / "MA" / f"{img.stem}.tif"
            out.append({"id": f"ddr/{img.stem}", "ds": "ddr", "split": split,
                        "img": str(img), "mask": str(mask) if mask.exists() else None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idrid")
    ap.add_argument("--ddr")
    ap.add_argument("--out", default="data/ma_index.json")
    a = ap.parse_args()
    items = (idrid_items(a.idrid) if a.idrid else []) + (ddr_items(a.ddr) if a.ddr else [])
    for k, it in enumerate(items, 1):
        img = cv2.imread(it["img"])
        h, w = img.shape[:2]
        it["size"] = [w, h]
        it["fov"] = [round(v, 1) for v in find_fov(img)]
        mas = []
        if it["mask"]:
            m = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (h, w):      # masks are sometimes stored at another size
                sx, sy = w / m.shape[1], h / m.shape[0]
                mas = [[x * sx, y * sy, bw * sx, bh * sy, ar * sx * sy] for x, y, bw, bh, ar in ma_list(m)]
            else:
                mas = ma_list(m)
        it["ma"] = mas
        if k % 50 == 0:
            print(f"{k}/{len(items)}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(a.out, "w"))
    # summary
    for ds in sorted({i["ds"] for i in items}):
        for sp in ("train", "val", "test"):
            sel = [i for i in items if i["ds"] == ds and i["split"] == sp]
            if not sel:
                continue
            n_ma = sum(len(i["ma"]) for i in sel)
            d = [math.sqrt(m[4] * 4 / math.pi) * R_NORM / i["fov"][2] for i in sel for m in i["ma"]]
            Rs = [i["fov"][2] for i in sel]
            print(f"{ds:5s} {sp:5s} снимков {len(sel):4d}, с МА {sum(1 for i in sel if i['ma']):4d}, МА {n_ma:6d}, "
                  f"R поля {np.median(Rs):6.0f} px, диаметр МА после нормировки: медиана {np.median(d) if d else 0:4.1f}, "
                  f"5–95 % {np.percentile(d, 5) if d else 0:4.1f}–{np.percentile(d, 95) if d else 0:4.1f} px")


if __name__ == "__main__":
    main()
