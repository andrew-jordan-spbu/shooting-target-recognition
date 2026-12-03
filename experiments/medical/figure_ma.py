"""Figure for the report: a crop of a test photo with ground truth and detections of each method.

Usage:  python figure_ma.py --id idrid/IDRiD_55 --out results/ma_example.jpg
"""
import argparse
import json

import cv2

COL = {"gt": (0, 255, 0), "cht": (255, 0, 255), "blobs": (255, 160, 0), "yolo_ma": (0, 0, 255)}
LABEL = {"gt": "разметка", "cht": "Хаф", "blobs": "DoH + бустинг", "yolo_ma": "YOLOv8m"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--crop", type=int, default=700)
    ap.add_argument("--out", default="results/ma_example.jpg")
    a = ap.parse_args()
    items = {i["id"]: i for i in json.load(open("data/norm/index.json"))}
    it = items[a.id]
    summ = json.load(open("results/summary.json"))
    ds = it["ds"]
    preds = {"cht": json.load(open("results/preds_cht.json"))[ds].get(a.id, []),
             "blobs": json.load(open("results/preds_blobs.json"))[ds].get(a.id, []),
             "yolo_ma": json.load(open("results/preds_yolo_ma.json")).get(a.id, [])}
    im = cv2.imread(it["img"])
    # crop around the densest MA area
    xs = [m[0] for m in it["ma"]]; ys = [m[1] for m in it["ma"]]
    best = max(it["ma"], key=lambda m: sum(abs(m[0] - x) < a.crop / 2 and abs(m[1] - y) < a.crop / 2 for x, y in zip(xs, ys)))
    x0 = int(min(max(0, best[0] - a.crop / 2), im.shape[1] - a.crop))
    y0 = int(min(max(0, best[1] - a.crop / 2), im.shape[0] - a.crop))
    tiles = []
    for name in ("gt", "cht", "blobs", "yolo_ma"):
        c = im[y0:y0 + a.crop, x0:x0 + a.crop].copy()
        for m in it["ma"]:
            cv2.circle(c, (int(m[0] - x0), int(m[1] - y0)), int(m[2] / 2 + 5), COL["gt"], 1, cv2.LINE_AA)
        if name != "gt":
            thr = summ[name][ds]["thr"]
            for p in preds[name]:
                if p[2] >= thr:
                    cv2.circle(c, (int(p[0] - x0), int(p[1] - y0)), 9, COL[name], 2, cv2.LINE_AA)
        c = cv2.resize(c, (500, 500), interpolation=cv2.INTER_AREA)
        tiles.append(c)
    row = cv2.hconcat(tiles)
    cv2.imwrite(a.out, row, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(a.out, "порядок: разметка | Хаф | DoH + бустинг | YOLOv8m; зелёный — разметка")


if __name__ == "__main__":
    main()
