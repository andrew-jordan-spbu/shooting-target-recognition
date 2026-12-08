"""YOLOv8m, RT-DETR-L и их объединение (recognition/fusion.py приложения) на пробоинах.

Берёт готовые предсказания yolo_predict.py (порог 0,05) по valid и test KNSA и BAT, объединяет
их той же функцией, что и приложение, подбирает порог каждого варианта по valid обоих датасетов (с шагом ползунка приложения, 0,05)
и считает P, R, F1, AP на очищенном test (как eval_holes.py --clean-test). Печатает пороги,
которые стоит поставить в приложении по умолчанию.

    ../../shooting_recognition/venv/bin/python eval_fusion.py \
        --data "~/Documents/9. CODE/KNSA-shooting-target" "~/Documents/9. CODE/Project-BAT-v30" \
        --yolo preds_yolo.json preds_yolo_bat.json --rtdetr preds_rtdetr.json preds_rtdetr_bat.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibration"))
sys.path.insert(0, str(HERE.parents[1] / "shooting_recognition"))
from eval_calibration import load_dataset  # noqa: E402
from eval_holes import ap, best_thr, gt_holes, prf  # noqa: E402
from recognition.fusion import fuse_detections  # noqa: E402


def load_preds(paths):
    out = {}
    for p in paths:
        out.update(json.load(open(p)))
    return out


def as_dets(boxes):
    """yolo_predict.py boxes → detections in the app's format."""
    return [{"confidence": b[4], "box": [b[0], b[1], b[2], b[3]], "score": 0, "class": "hole"} for b in boxes]


def as_points(dets):
    """→ (x, y, conf, r) for eval_holes.match."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        out.append(((x1 + x2) / 2, (y1 + y2) / 2, d["confidence"], 0.25 * (x2 - x1 + y2 - y1)))
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", nargs="+", required=True)
    ap_.add_argument("--yolo", nargs="+", default=["preds_yolo.json", "preds_yolo_bat.json"])
    ap_.add_argument("--rtdetr", nargs="+", default=["preds_rtdetr.json", "preds_rtdetr_bat.json"])
    ap_.add_argument("--out", default="results/fusion.json")
    args = ap_.parse_args()
    py, pr = load_preds(args.yolo), load_preds(args.rtdetr)

    items = []
    for dpath in args.data:
        dd = Path(os.path.expanduser(dpath))
        tag = "KNSA" if "KNSA" in dd.name else ("BAT" if "BAT" in dd.name else dd.name)
        for it in load_dataset(dd):
            it["ds"] = tag
            items.append(it)

    def group(source):  # кадры одного видео — одна группа (как в leak_check.py)
        return re.sub(r"_\d{2}$", "", source)
    seen = {group(i["source"]) for i in items if i["split"] in ("train", "valid")}
    items = [i for i in items if i["split"] == "valid" or (i["split"] == "test" and group(i["source"]) not in seen)]

    preds = {"YOLOv8m": {}, "RT-DETR-L": {}, "Объединение": {}}
    gts = {}
    for it in items:
        name = os.path.basename(it["path"])
        h, w = cv2.imread(it["path"]).shape[:2]
        gts[it["path"]] = gt_holes(it, w, h)
        a, b = as_dets(py[name]["boxes"]), as_dets(pr[name]["boxes"])
        preds["YOLOv8m"][it["path"]] = as_points(a)
        preds["RT-DETR-L"][it["path"]] = as_points(b)
        preds["Объединение"][it["path"]] = as_points(fuse_detections(a, b))

    def subset(split, ds=None):
        return {i["path"]: gts[i["path"]] for i in items if i["split"] == split and (ds is None or i["ds"] == ds)}

    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)   # шаг ползунка порога в приложении
    valid = subset("valid")
    thr = {m: float(best_thr(p, valid, grid)) for m, p in preds.items()}
    print("пороги по valid:", {m: round(t, 2) for m, t in thr.items()})

    summary = {"thresholds": thr, "test": []}
    for ds in sorted({i["ds"] for i in items}):
        g = subset("test", ds)
        print(f"\n=== {ds}, очищенный test: {len(g)} фото, {sum(len(v) for v in g.values())} пробоин ===")
        print(f"{'модель':<14}{'порог':>6}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'TP':>6}{'FP':>6}")
        for m, p in preds.items():
            P, R, F, tp, fp, _ = prf(p, g, thr[m])
            A = ap(p, g)
            print(f"{m:<14}{thr[m]:>6.2f}{P:>7.3f}{R:>7.3f}{F:>7.3f}{A:>7.3f}{tp:>6}{fp:>6}")
            summary["test"].append({"dataset": ds, "model": m, "thr": thr[m], "P": P, "R": R, "F1": F, "AP": A,
                                    "TP": tp, "FP": fp})
        ms = {m: np.median([src[os.path.basename(k)]["ms"] for k in g]) for m, src in (("YOLOv8m", py), ("RT-DETR-L", pr))}
        print("время на фото (медиана, устройство — то, на котором считались предсказания):",
              {m: f"{v:.0f} мс" for m, v in ms.items()})
    Path(args.out).parent.mkdir(exist_ok=True)
    json.dump(summary, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
