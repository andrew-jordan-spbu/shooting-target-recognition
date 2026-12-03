"""Проверка утечки между KNSA и Project BAT v30 и метрики YOLO на «чистом» test.

BAT v30 на Roboflow собран в том числе из фото KNSA, и разбиения двух датасетов не согласованы:
фото из KNSA test лежат в BAT train. Модель, обученная на KNSA + BAT (рабочая best.pt) или только на BAT,
видела их при обучении. Здесь test каждого датасета чистится от фото, чей источник (имя до `_jpg.rf.…`,
для кадров видео — без суффикса `_NN`) встречается в train/valid любого из двух датасетов, и метрики
считаются заново.

    ../../.venv-exp/bin/python leak_check.py --yolo old:preds_yolo.json,preds_yolo_bat.json \
        new_v8:new/preds_knsa_v8.json,new/preds_bat_v8.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibration"))
sys.path.insert(0, str(HERE.parents[1] / "shooting_recognition"))
from eval_calibration import load_dataset  # noqa: E402
from eval_holes import gt_holes, prf  # noqa: E402

DATA = {"KNSA": Path.home() / "Documents/9. CODE/KNSA-shooting-target",
        "BAT": Path.home() / "Documents/9. CODE/Project-BAT-v30"}
CONF = 0.35


def group(source):
    """Video frames of one clip (20230310_200325_03, _06) are one group."""
    return re.sub(r"_\d{2}$", "", source)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--yolo", nargs="+", required=True, help="метка:файл1,файл2 (JSON имя фото → boxes)")
    a.add_argument("--out", default=str(HERE / "new" / "leak_check.json"))
    args = a.parse_args()

    items = {ds: load_dataset(p) for ds, p in DATA.items()}
    seen = {group(i["source"]) for ds in items for i in items[ds] if i["split"] in ("train", "valid")}
    seen_by = {ds: {group(i["source"]) for i in items[ds] if i["split"] in ("train", "valid")} for ds in items}
    test = {ds: [i for i in items[ds] if i["split"] == "test"] for ds in items}
    report = {"leak": {}, "metrics": {}}
    for ds, its in test.items():
        leak = {o: sorted({i["source"] for i in its if group(i["source"]) in seen_by[o]}) for o in items}
        clean = [i for i in its if group(i["source"]) not in seen]
        report["leak"][ds] = {"test": len(its), "clean": len(clean),
                              **{f"in_{o}_train_valid": len(v) for o, v in leak.items()}, "sources": leak}
        print(f"{ds} test: {len(its)} фото, чистых {len(clean)}; источники в train/valid: "
              + ", ".join(f"{o} — {len(v)}" for o, v in leak.items()))

    sizes = {}
    for ds, its in test.items():
        for i in its:
            im = cv2.imread(i["path"])
            sizes[i["path"]] = (im.shape[1], im.shape[0])
    for spec in args.yolo:
        label, files = spec.split(":")
        preds = {}
        for f in files.split(","):
            preds.update(json.load(open(HERE / f)))
        res = {}
        for ds, its in test.items():
            for part, sub in (("весь test", its),
                              ("чистый test", [i for i in its if group(i["source"]) not in seen])):
                gts = {i["path"]: gt_holes(i, *sizes[i["path"]]) for i in sub}
                pb = {i["path"]: [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4])
                                  for b in preds.get(os.path.basename(i["path"]), {}).get("boxes", [])] for i in sub}
                P, R, F1, tp, fp, n = prf(pb, gts, CONF)
                res[f"{ds} {part}"] = {"P": P, "R": R, "F1": F1, "TP": tp, "FP": fp, "n_gt": n, "n_img": len(sub)}
                print(f"{label:8s} {ds:4s} {part:11s} фото {len(sub):3d} пробоин {n:3d}  "
                      f"P {P:.3f} R {R:.3f} F1 {F1:.3f}  FP {fp}")
        report["metrics"][label] = res
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("итоги:", args.out)


if __name__ == "__main__":
    main()
