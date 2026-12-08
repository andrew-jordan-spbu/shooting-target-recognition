"""Значима ли разница F1 детекторов пробоин на очищенном test: парный бутстреп по группам фото.

Модели сравниваются с эталонной (--ref) на одних и тех же фото. Фото одного видео (кадры _00, _01, …)
почти одинаковы, поэтому выборка повторяется по группам, а не по фото (как leak_check.py и eval_holes.py
--clean-test). Для каждой из B выборок считается разница F1 (по суммарным TP, FP и числу пробоин),
печатаются точечная разница, 95 % интервал и доля выборок, где модель не лучше эталона.

Порог — общий (--thr, как в таблице 2 отчёта) и, отдельно, свой у каждой модели по valid обоих датасетов.
Предсказания всех моделей должны быть посчитаны на одном устройстве: на MPS и CUDA рамки с уверенностью
около порога расходятся, и это меняет F1 на очищенном KNSA сильнее, чем разница между моделями
(для отчёта — CUDA в CT 153, контейнер из образа приложения, yolo_predict.py --device 0).

    ../../.venv-exp/bin/python bootstrap_holes.py \
        --data "~/Documents/9. CODE/KNSA-shooting-target" "~/Documents/9. CODE/Project-BAT-v30" \
        --model "YOLOv8m, KNSA + BAT=preds_yolo.json,preds_yolo_bat.json" \
        --model "YOLOv8m, только BAT=a_knsa.json,a_bat.json" --ref "YOLOv8m, KNSA + BAT"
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
from eval_calibration import load_dataset  # noqa: E402
from eval_holes import best_thr, gt_holes, match, prf  # noqa: E402


def group(source):
    return re.sub(r"_\d{2}$", "", source)


def points(entry):
    return [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4], 0.25 * (b[2] - b[0] + b[3] - b[1])) for b in entry["boxes"]]


def counts(preds, gts, keys, thr):
    """→ массив [TP, FP, число пробоин] по каждому фото."""
    out = []
    for k in keys:
        res, _ = match([p for p in preds[k] if p[2] >= thr], gts[k])
        tp = sum(ok for _, ok in res)
        out.append((tp, len(res) - tp, len(gts[k])))
    return np.asarray(out, np.float64)


def f1(c):
    """c: (..., 3) суммы TP, FP, GT → F1 = 2TP / (2TP + FP + FN)."""
    tp, fp, n = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(tp + fp + n, 1e-9)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", nargs="+", required=True)
    ap_.add_argument("--model", action="append", required=True, help="'название=файл1,файл2' (предсказания yolo_predict.py)")
    ap_.add_argument("--ref", required=True, help="название эталонной модели")
    ap_.add_argument("--thr", type=float, default=0.35)
    ap_.add_argument("-B", type=int, default=10000)
    ap_.add_argument("--out", default="results/bootstrap_holes.json")
    a = ap_.parse_args()
    models = {}
    for spec in a.model:
        name, files = spec.split("=", 1)
        models[name] = {}
        for f in files.split(","):
            models[name].update(json.load(open(f)))

    items = []
    for dpath in a.data:
        dd = Path(os.path.expanduser(dpath))
        tag = "KNSA" if "KNSA" in dd.name else ("BAT" if "BAT" in dd.name else dd.name)
        for it in load_dataset(dd):
            it["ds"] = tag
            items.append(it)
    seen = {group(i["source"]) for i in items if i["split"] in ("train", "valid")}
    items = [i for i in items if i["split"] == "valid" or (i["split"] == "test" and group(i["source"]) not in seen)]

    gts, preds = {}, {m: {} for m in models}
    for it in items:
        name = os.path.basename(it["path"])
        h, w = cv2.imread(it["path"]).shape[:2]
        gts[it["path"]] = gt_holes(it, w, h)
        for m, src in models.items():
            preds[m][it["path"]] = points(src[name])

    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    valid = {i["path"]: gts[i["path"]] for i in items if i["split"] == "valid"}
    own = {m: float(best_thr(p, valid, grid)) for m, p in preds.items()}
    print("свой порог по valid:", {m: round(t, 2) for m, t in own.items()})

    rng = np.random.default_rng(0)
    summary = []
    for ds in ("BAT", "KNSA", "BAT + KNSA"):
        test = [i for i in items if i["split"] == "test" and (ds == "BAT + KNSA" or i["ds"] == ds)]
        keys = [i["path"] for i in test]
        groups = sorted({(i["ds"], group(i["source"])) for i in test})
        gidx = np.asarray([groups.index((i["ds"], group(i["source"]))) for i in test])
        G = len(groups)
        # повторная выборка групп: сколько раз взята каждая группа в каждой из B выборок
        draws = rng.integers(0, G, size=(a.B, G))
        times = np.stack([np.bincount(d, minlength=G) for d in draws])            # B × G
        print(f"\n=== {ds}, очищенный test: {len(test)} фото, {G} групп, "
              f"{sum(len(gts[k]) for k in keys)} пробоин ===")
        for mode in ("общий", "свой"):
            per_group = {}
            for m in models:
                thr = a.thr if mode == "общий" else own[m]
                c = counts(preds[m], gts, keys, thr)
                per_group[m] = np.stack([c[gidx == g].sum(0) for g in range(G)])   # G × 3
            ref = per_group[a.ref]
            f_ref = f1(ref.sum(0))
            print(f"порог {mode}: {a.ref}: F1 {f_ref:.3f}")
            for m in models:
                if m == a.ref:
                    continue
                c = per_group[m]
                d0 = f1(c.sum(0)) - f_ref
                bs = f1(times @ c) - f1(times @ ref)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                p = float(np.mean(bs <= 0))
                tp, fp, n = c.sum(0); tpr, fpr, _ = ref.sum(0)
                print(f"  {m:<22} F1 {f1(c.sum(0)):.3f}  Δ {d0:+.3f}  95 % ДИ [{lo:+.3f}; {hi:+.3f}]  "
                      f"доля Δ ≤ 0: {p:.3f}  (TP {tp:.0f} vs {tpr:.0f}, FP {fp:.0f} vs {fpr:.0f})")
                summary.append({"test": ds, "threshold": mode, "model": m, "ref": a.ref,
                                "thr": a.thr if mode == "общий" else own[m], "thr_ref": a.thr if mode == "общий" else own[a.ref],
                                "F1": float(f1(c.sum(0))), "F1_ref": float(f_ref), "delta": float(d0),
                                "ci95": [float(lo), float(hi)], "p_le0": p, "groups": G, "photos": len(test)})
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(summary, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
