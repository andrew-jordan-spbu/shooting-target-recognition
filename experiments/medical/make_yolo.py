"""YOLO dataset of 640×640 tiles cut from the normalised photos (make_norm.py).

Every tile with an MA is kept, empty tiles with probability NEG_KEEP (train/val only).
Boxes are squares of side max(MIN_BOX, 1.5·diameter) around the MA centre: the masks give
only a few pixels, and the detector needs a little context around the dot.

Usage:  python make_yolo.py --norm data/norm --out data/yolo_ma
"""
import argparse
import json
import random
from pathlib import Path

import cv2

from ma_classic import preprocess_expert, preprocess_paper

TILE, STRIDE = 640, 512
MIN_BOX = 12.0
NEG_KEEP = 0.1


def tiles(w, h):
    xs = list(range(0, max(1, w - TILE) + 1, STRIDE))
    ys = list(range(0, max(1, h - TILE) + 1, STRIDE))
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(x, y) for y in ys for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", default="data/norm")
    ap.add_argument("--out", default="data/yolo_ma")
    ap.add_argument("--input", choices=["rgb", "paper", "expert"], default="rgb",
                    help="paper: ma_classic.preprocess_paper; expert: ma_classic.preprocess_expert (green, polynomial residual, Cr)")
    a = ap.parse_args()
    random.seed(0)
    items = json.load(open(Path(a.norm) / "index.json"))
    out = Path(a.out)
    stats = {}
    for it in items:
        if it["split"] == "test":
            continue
        im = cv2.imread(it["img"])
        mask = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE)
        if a.input == "paper":
            im = preprocess_paper(im, mask > 0)
        elif a.input == "expert":
            im = preprocess_expert(im, mask > 0)
        h, w = im.shape[:2]
        for x0, y0 in tiles(w, h):
            if mask[y0:y0 + TILE, x0:x0 + TILE].mean() < 5:
                continue
            boxes = [(x - x0, y - y0, max(MIN_BOX, 1.5 * d)) for x, y, d in it["ma"]
                     if x0 <= x < x0 + TILE and y0 <= y < y0 + TILE]
            if not boxes and random.random() > NEG_KEEP:
                continue
            name = f"{it['ds']}_{Path(it['img']).stem}_{x0}_{y0}"
            (out / "images" / it["split"]).mkdir(parents=True, exist_ok=True)
            (out / "labels" / it["split"]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / it["split"] / f"{name}.jpg"),
                        im[y0:y0 + TILE, x0:x0 + TILE], [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(out / "labels" / it["split"] / f"{name}.txt", "w") as f:
                for bx, by, s in boxes:
                    f.write(f"0 {bx / TILE:.6f} {by / TILE:.6f} {s / TILE:.6f} {s / TILE:.6f}\n")
            k = (it["split"], bool(boxes))
            stats[k] = stats.get(k, 0) + 1
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: microaneurysm\n")
    for (sp, pos), n in sorted(stats.items()):
        print(f"{sp:5s} {'с МА' if pos else 'пустые'}: {n}")


if __name__ == "__main__":
    main()
