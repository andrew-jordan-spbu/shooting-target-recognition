"""Sliding-window YOLO inference on normalised photos → JSON id → [[x, y, conf, r]].

Run where the GPU is (CT 153):  python yolo_ma_predict.py --weights best.pt --norm data/norm --out preds_yolo_ma.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO

from make_yolo import TILE, tiles
from ma_classic import nms, preprocess_expert, preprocess_paper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--norm", default="data/norm")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--out", default="preds_yolo_ma.json")
    ap.add_argument("--input", choices=["rgb", "paper", "expert"], default="rgb")
    ap.add_argument("--imgsz", type=int, default=TILE, help="network input size for a tile (1280 = 2x upscale)")
    ap.add_argument("--arch", choices=["yolo", "rtdetr"], default="yolo", help="ultralytics model class")
    a = ap.parse_args()
    model = (RTDETR if a.arch == "rtdetr" else YOLO)(a.weights)
    items = [i for i in json.load(open(Path(a.norm) / "index.json")) if i["split"] in a.splits]
    out, t_total = {}, 0.0
    for n, it in enumerate(items, 1):
        im = cv2.imread(it["img"])
        if a.input == "paper":
            im = preprocess_paper(im, cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 0)
        elif a.input == "expert":
            im = preprocess_expert(im, cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 0)
        h, w = im.shape[:2]
        crops, offs = [], []
        for x0, y0 in tiles(w, h):
            crops.append(im[y0:y0 + TILE, x0:x0 + TILE]); offs.append((x0, y0))
        t0 = time.perf_counter()
        res = model.predict(crops, imgsz=a.imgsz, conf=a.conf, verbose=False, batch=16 if a.imgsz <= TILE else 4)
        t_total += time.perf_counter() - t0
        dets = []
        for (x0, y0), r in zip(offs, res):
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                dets.append(((x1 + x2) / 2 + x0, (y1 + y2) / 2 + y0, float(c), (x2 - x1) / 3))
        out[it["id"]] = [list(d) for d in nms(dets, 4.0)]
        if n % 50 == 0:
            print(f"{n}/{len(items)}", flush=True)
    json.dump(out, open(a.out, "w"))
    print(f"снимков {len(items)}, {t_total / max(1, len(items)):.2f} с на снимок (только сеть)")


if __name__ == "__main__":
    main()
