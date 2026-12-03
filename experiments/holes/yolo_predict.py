"""Предсказания YOLO по фото KNSA (низкий порог) — для сравнения с классическим детектором.

    ../../shooting_recognition/venv/bin/python yolo_predict.py --data "~/Documents/9. CODE/KNSA-shooting-target" \
        --weights ../../shooting_recognition/recognition/weights/best.pt --out preds_yolo.json
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="preds_yolo.json")
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--splits", default="train,valid,test", help="какие части датасета прогонять")
    args = ap.parse_args()
    model = YOLO(args.weights)
    data = Path(os.path.expanduser(args.data))
    out = {}
    paths = sorted(p for s in args.splits.split(",") for p in glob.glob(str(data / s / "images" / "*")))
    model.predict(paths[0], conf=args.conf, device=args.device, verbose=False)  # прогрев
    for p in paths:
        t0 = time.perf_counter()
        r = model.predict(p, conf=args.conf, device=args.device, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000
        out[os.path.basename(p)] = {
            "ms": dt,
            "boxes": [[*map(float, b.xyxy[0].tolist()), float(b.conf[0])] for b in r.boxes],
        }
    json.dump(out, open(args.out, "w"))
    print(f"{len(out)} фото, сохранено в {args.out}")


if __name__ == "__main__":
    main()
