"""Обзорная схема пункта 4: поиск микроаневризм (МА) на снимках глазного дна, с проблемами на панелях.

Парный лист к pipeline_overview.py (мишени), в том же оформлении. Пример — IDRiD_55 (test),
цифры — по test IDRiD (27 снимков, 1085 МА) и DDR (225 снимков, 2041 МА) из experiments/medical/results.

    ../../.venv-exp/bin/python ma_overview.py            # → ma_overview.png
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
MED = HERE.parent / "medical"
sys.path.insert(0, str(MED))
sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import eval_ma as ev  # noqa: E402
import ma_classic as MC  # noqa: E402
from ma_data import R_NORM, find_fov  # noqa: E402
from ma_extra import distractor_maps  # noqa: E402
from pipeline_overview import BLUE, ORANGE, RED, note, show, title  # noqa: E402

SAMPLE = "idrid/IDRiD_55"
CROP = 400
TILE, STRIDE = 640, 512
METHODS = {"cht": "Круговой Хаф", "blobs": "DoH + бустинг", "yolo_ma": "YOLOv8m"}
MCOL = {"cht": "#8e24aa", "blobs": "#fb8c00", "yolo_ma": "#1e88e5"}


def flags(preds, gts):
    """Greedy one-to-one matching as in eval_ma: (per-pred tp flags in input order, per-GT found flags)."""
    pt = np.zeros(len(preds), bool)
    gf = np.zeros(len(gts), bool)
    if not preds or not gts:
        return pt, gf
    g = np.asarray(gts, float)
    tol = np.maximum(ev.TOL_MIN, g[:, 2])
    tree = cKDTree(g[:, :2])
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][2]):
        best, bd = -1, math.inf
        for j in tree.query_ball_point(preds[i][:2], r=float(tol.max())):
            d = math.hypot(preds[i][0] - g[j, 0], preds[i][1] - g[j, 1])
            if not gf[j] and d <= tol[j] and d < bd:
                best, bd = j, d
        if best >= 0:
            gf[best] = pt[i] = True
    return pt, gf


def densest(ma, size, shape):
    xs = np.array([m[0] for m in ma]); ys = np.array([m[1] for m in ma])
    best = max(ma, key=lambda m: np.sum((np.abs(xs - m[0]) < size / 2) & (np.abs(ys - m[1]) < size / 2)))
    x0 = int(min(max(0, best[0] - size / 2), shape[1] - size))
    y0 = int(min(max(0, best[1] - size / 2), shape[0] - size))
    return x0, y0


def crop_rgb(im, x0, y0, s=CROP):
    """Crop for display: CLAHE on the L channel only (the detectors see the raw pixels)."""
    lab = cv2.cvtColor(im[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gt_circles(ax, ma, x0, y0, s=CROP, col="#00e676", lw=1.2):
    for x, y, d in ma:
        if x0 <= x < x0 + s and y0 <= y < y0 + s:
            ax.add_patch(Circle((x - x0, y - y0), d / 2 + 4, fill=False, ec=col, lw=lw))


def dets_on_crop(ax, dets, gts, x0, y0, col, s=CROP, r=7):
    pt, gf = flags(dets, gts)
    for (x, y, *_), ok in zip(dets, pt):
        if x0 <= x < x0 + s and y0 <= y < y0 + s:
            ax.add_patch(Rectangle((x - x0 - r, y - y0 - r), 2 * r, 2 * r, fill=False,
                                   ec=col if ok else "#ff1744", lw=1.5))
    for (x, y, d), f in zip(gts, gf):
        if not f and x0 <= x < x0 + s and y0 <= y < y0 + s:
            ax.add_patch(Circle((x - x0, y - y0), d / 2 + 5, fill=False, ec="#ffd600", lw=1.6, ls="--"))
    return pt, gf


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(HERE / "ma_overview.png"))
    a.add_argument("--dpi", type=int, default=110)
    args = a.parse_args()
    os.chdir(MED)                                     # index paths are relative to experiments/medical

    items = json.load(open("data/norm/index.json"))
    by_id = {i["id"]: i for i in items}
    raw_idx = {i["id"]: i for i in json.load(open("data/ma_index.json"))}
    summ = json.load(open("results/summary.json"))
    extra = json.load(open("results/extra_yolov8m.json"))["yolo_ma"]
    preds = {"cht": json.load(open("results/preds_cht.json")),
             "blobs": json.load(open("results/preds_blobs.json")),
             "yolo_ma": json.load(open("results/preds_yolo_ma.json"))}
    get = lambda m, it: (preds[m][it["ds"]] if m != "yolo_ma" else preds[m]).get(it["id"], [])  # noqa: E731
    test = {ds: [i for i in items if i["ds"] == ds and i["split"] == "test"] for ds in ("idrid", "ddr")}

    it = by_id[SAMPLE]
    im, mask = ev.load(it)
    ma = it["ma"]
    x0, y0 = densest(ma, CROP, im.shape)
    thr = {m: {ds: summ[m][ds]["thr"] for ds in test} for m in METHODS}
    sel = {m: [p for p in get(m, it) if p[2] >= thr[m]["idrid"]] for m in METHODS}

    fig = plt.figure(figsize=(27, 27))
    gs = fig.add_gridspec(4, 5, left=0.045, right=0.99, top=0.925, bottom=0.1, wspace=0.18, hspace=0.78)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(5)] for r in range(4)]

    # ─ ряд 1: данные ─
    orig = cv2.imread(raw_idx[SAMPLE]["img"])
    cx, cy, R = find_fov(orig)
    k = R_NORM / R
    ox, oy = max(0, int(cx * k - R_NORM)), max(0, int(cy * k - R_NORM))
    a1 = ax[0][0]; show(a1, orig)
    a1.add_patch(Circle((cx, cy), R, fill=False, ec="#00e676", lw=1.5, ls="--"))
    a1.add_patch(Rectangle(((x0 + ox) / k, (y0 + oy) / k), CROP / k, CROP / k, fill=False, ec="#ffd600", lw=2))
    title(a1, 1, "Исходный снимок", f"IDRiD_55, {orig.shape[1]}×{orig.shape[0]}; пунктир — поле зрения (FOV); "
                                    f"жёлтое — фрагмент панелей 6–10, 13 (контраст усилен)")
    n_idrid = sum(1 for i in items if i["ds"] == "idrid")
    n_ddr = sum(1 for i in items if i["ds"] == "ddr")
    note(a1, RED, f"мало данных с разметкой каждой МА: IDRiD — {n_idrid} снимков (одна клиника, одна камера), "
                  f"DDR — {n_ddr} снимков разных камер. На обучение идут 44 + 383 снимка; "
                  "стандартный для сравнения e-ophtha-MA у нас не используется.")

    a2 = ax[0][1]
    rng = np.random.default_rng(1)
    rows = []
    for ds in ("idrid", "ddr"):
        cand = [(i, m) for i in test[ds] for m in i["ma"]]
        pick = [cand[j] for j in rng.choice(len(cand), 6, replace=False)]
        row = []
        for i2, (x, y, d) in pick:
            img2 = cv2.imread(i2["img"])
            h = 20
            xi, yi = int(np.clip(x, h, img2.shape[1] - h)), int(np.clip(y, h, img2.shape[0] - h))
            p = cv2.resize(img2[yi - h:yi + h, xi - h:xi + h], (120, 120), interpolation=cv2.INTER_NEAREST)
            row.append(cv2.copyMakeBorder(p, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        rows.append(np.hstack(row))
    show(a2, np.vstack(rows))
    a2.text(4, 14, "IDRiD", color="white", fontsize=9, bbox=dict(fc="#37474f", ec="none", pad=1))
    a2.text(4, 140, "DDR", color="white", fontsize=9, bbox=dict(fc="#37474f", ec="none", pad=1))
    title(a2, 2, "Как выглядит МА", "случайные МА из test, окно 40×40 px нормированного снимка, ×3")
    note(a2, RED, "МА — 1–2 десятка пикселей низкого контраста, края размыты; на DDR многие почти не "
                  "отличимы от шума, сжатия JPEG и точек на сосудах. Разметка — маски, МА = связная "
                  "компонента: слипшиеся МА становятся одной.")

    a3 = ax[0][2]
    for ds, col in (("idrid", "#1e88e5"), ("ddr", "#fb8c00")):
        d = [m[2] for i in items if i["ds"] == ds for m in i["ma"]]
        a3.hist(d, bins=np.arange(2, 40, 1), density=True, histtype="step", lw=2, color=col,
                label=f"{ds.upper()}: медиана {np.median(d):.1f} px")
    a3.axvline(8, color="#c0392b", ls="--"); a3.text(8.5, a3.get_ylim()[1] * 0.9, "шаг сетки YOLO\n(stride 8)", color="#c0392b", fontsize=9)
    a3.set_xlabel("диаметр МА после нормировки, px"); a3.set_ylabel("доля МА"); a3.legend(fontsize=9)
    title(a3, 3, "Размер МА", "диаметр = max(w, h) компоненты маски; все разбиения")
    note(a3, RED, "МА занимают 1–2 ячейки самого мелкого слоя YOLO (P3, шаг 8 px). Рамка в разметке "
                  "искусственная: квадрат max(12 px, 1,5·d) — сеть учится на рамках, которых в данных нет.", y=-0.15)

    a4 = ax[0][3]
    ddr_it = max(test["ddr"], key=lambda i: len(i["ma"]))
    ddr_im = cv2.imread(ddr_it["img"])
    dx0, dy0 = densest(ddr_it["ma"], 160, ddr_im.shape)
    ix0, iy0 = densest(ma, 160, im.shape)
    pair = np.hstack([crop_rgb(im, ix0, iy0, 160), np.full((160, 6, 3), 255, np.uint8), crop_rgb(ddr_im, dx0, dy0, 160)])
    a4.imshow(pair); a4.set_xticks([]); a4.set_yticks([])
    gt_circles(a4, ma, ix0, iy0, 160)
    for x, y, d in ddr_it["ma"]:
        if dx0 <= x < dx0 + 160 and dy0 <= y < dy0 + 160:
            a4.add_patch(Circle((x - dx0 + 166, y - dy0), d / 2 + 4, fill=False, ec="#00e676", lw=1.2))
    k_ddr = np.median([i["k"] for i in items if i["ds"] == "ddr"])
    k_idr = np.median([i["k"] for i in items if i["ds"] == "idrid"])
    title(a4, 4, "Нормировка по полю зрения", f"радиус FOV → {R_NORM:.0f} px; слева IDRiD (×{k_idr:.2f}), справа DDR (×{k_ddr:.2f})")
    note(a4, ORANGE, "масштаб по радиусу FOV предполагает одинаковый угол обзора камеры, а у IDRiD 50°, DDR — "
                     "снимки разных камер и клиник. IDRiD при этом сжимается в 0,7 раза — теряется деталь самых мелких МА; "
                     "FOV ищется простым порогом по красному каналу.")

    a5 = ax[0][4]
    for ds, col in (("idrid", "#1e88e5"), ("ddr", "#fb8c00")):
        n = [len(i["ma"]) for i in test[ds]]
        a5.hist(n, bins=np.arange(0, 100, 4), alpha=0.6, color=col, label=f"{ds.upper()} test: {len(n)} снимков")
    n0 = sum(1 for i in test["ddr"] if not i["ma"])
    a5.set_xlabel("число МА на снимке"); a5.set_ylabel("снимков"); a5.legend(fontsize=9)
    title(a5, 5, "Число МА на снимок (test)", f"IDRiD: 3–96; DDR: {n0} из {len(test['ddr'])} снимков без МА")
    note(a5, ORANGE, f"DDR test наполовину ({n0} снимков) состоит из снимков без МА — там есть другие поражения. "
                     "Метрика статьи «число МА ±5 %» на снимке с 10 МА допускает ошибку ±1, с 60 МА — ±3.", y=-0.15)

    # ─ ряд 2: классика ─
    b1 = ax[1][0]
    cm = MC.cht_map(im, mask)
    b1.imshow(cm[y0:y0 + CROP, x0:x0 + CROP], cmap="gray"); b1.set_xticks([]); b1.set_yticks([])
    gt_circles(b1, ma, x0, y0)
    title(b1, 6, "Предобработка из статьи", "0,5R + 0,5G → медиана 25 − серое → CLAHE (cht_map)")
    note(b1, ORANGE, "разность с медианой подсвечивает и МА, и сосуды, и края кровоизлияний одинаково; "
                     "размер ядра медианы и CLAHE в статье не указаны — подобраны нами.")

    b2 = ax[1][1]
    b2.imshow(crop_rgb(im, x0, y0)); b2.set_xticks([]); b2.set_yticks([])
    dets_on_crop(b2, sel["cht"], ma, x0, y0, MCOL["cht"])
    s = summ["cht"]
    title(b2, 7, "Круговой Хаф (как в статье)", f"param1 = 40, param2 = 13, r = 3–11 px (сетка из 72 вариантов на val)")
    note(b2, RED, f"F1 {s['idrid']['F1']:.2f} (IDRiD) и {s['ddr']['F1']:.2f} (DDR), CPM 0,02 против 0,62–0,70 в статье. "
                  "У МА нет чёткой окружности: градиентный Хаф либо молчит, либо при низком param2 даёт "
                  "десятки тысяч окружностей на снимок.")

    gray = MC._gray(im); gray[~mask] = float(np.median(gray[mask]))
    sub = gray[max(0, y0 - 40):y0 + CROP + 40, max(0, x0 - 40):x0 + CROP + 40]
    best = np.full(sub.shape, 0, np.float32)
    for sg in MC.SIGMAS:
        hxx, hyy, hxy = MC._hessian(sub, sg)
        tr = hxx + hyy
        disc = np.sqrt(np.maximum(((hxx - hyy) / 2) ** 2 + hxy ** 2, 0))
        det = np.where(tr / 2 - disc > 0, hxx * hyy - hxy * hxy, 0)
        best = np.maximum(best, det)
    oy_, ox_ = y0 - max(0, y0 - 40), x0 - max(0, x0 - 40)
    b3 = ax[1][2]
    b3.imshow(np.sqrt(best[oy_:oy_ + CROP, ox_:ox_ + CROP]), cmap="magma"); b3.set_xticks([]); b3.set_yticks([])
    gt_circles(b3, ma, x0, y0, col="#00e676", lw=0.9)
    title(b3, 8, "Карта DoH, только тёмные пятна", f"σ ∈ {MC.SIGMAS}; оба собственных значения > 0")
    note(b3, ORANGE, "DoH отвечает и на пересечения и изгибы сосудов, и на мелкие кровоизлияния, и на "
                     "пигментацию. Те же масштабы и подход, что для пробоин, — переносится почти без изменений.")

    xy, sig, X = MC.candidates(im, mask)
    b4 = ax[1][3]
    b4.imshow(crop_rgb(im, x0, y0)); b4.set_xticks([]); b4.set_yticks([])
    cd = [(float(x), float(y), 1.0) for x, y in xy]
    pt, gf = flags(cd, ma)
    inside = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + CROP) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + CROP)
    b4.plot(xy[inside & ~pt, 0] - x0, xy[inside & ~pt, 1] - y0, ".", color="#ff1744", ms=4)
    for (x, y), ok in zip(xy[inside & pt], pt[inside & pt]):
        b4.add_patch(Circle((x - x0, y - y0), 6, fill=False, ec="#00e676", lw=1.4))
    title(b4, 9, "Кандидаты DoH", f"на снимке {len(xy)} кандидатов (предел {MC.MAX_CANDS}), на МА — {int(pt.sum())} из {len(ma)}")
    note(b4, RED, f"на test кандидаты покрывают ≈ 87 % МА — потолок полноты классики. На этом снимке на одну МА "
                  f"приходится ~{len(xy) // max(len(ma), 1)} кандидатов-помех: классификатор работает в сильном "
                  "дисбалансе классов.")

    b5 = ax[1][4]
    b5.imshow(crop_rgb(im, x0, y0)); b5.set_xticks([]); b5.set_yticks([])
    dets_on_crop(b5, sel["blobs"], ma, x0, y0, MCOL["blobs"])
    s = summ["blobs"]
    title(b5, 10, "DoH + бустинг", "18 признаков + фрагмент 9×9 → бустинг; красное — ложные")
    note(b5, RED, f"F1 {s['idrid']['F1']:.2f} / {s['ddr']['F1']:.2f}, CPM {s['idrid']['cpm']:.2f} / {s['ddr']['cpm']:.2f} "
                  "(IDRiD / DDR). Ложные — на сосудах и краях кровоизлияний; классика опять на 0,1 F1 ниже YOLO.")

    # ─ ряд 3: YOLO ─
    c1 = ax[2][0]
    show(c1, im)
    for ty in range(0, max(1, im.shape[0] - TILE) + STRIDE, STRIDE):
        for tx in range(0, max(1, im.shape[1] - TILE) + STRIDE, STRIDE):
            c1.add_patch(Rectangle((tx, ty), TILE, TILE, fill=False, ec="#ffd600", lw=0.8, alpha=0.8))
    nt = len(range(0, max(1, im.shape[0] - TILE) + STRIDE, STRIDE)) * len(range(0, max(1, im.shape[1] - TILE) + STRIDE, STRIDE))
    title(c1, 11, "Тайлы для YOLOv8m", f"нормированный снимок {im.shape[1]}×{im.shape[0]} → {nt} тайлов 640, шаг 512")
    note(c1, ORANGE, "сеть видит только окно 640 px: контекст (где диск, где сосуды) теряется, на стыках тайлов "
                     "дубли гасятся NMS. Пустые тайлы прорежены до 10 % — частота фона в обучении искажена.")

    rows_ = list(csv.DictReader(open(Path.home() / "datasets/ma_runs/ma_yolov8m/results.csv")))
    ep = [int(r["epoch"]) for r in rows_]
    c2 = ax[2][1]
    c2.plot(ep, [float(r["train/box_loss"]) for r in rows_], color="#1e88e5", label="train box loss")
    c2.plot(ep, [float(r["val/box_loss"]) for r in rows_], color="#e53935", label="val box loss")
    c2.set_xlabel("эпоха"); c2.set_ylabel("loss"); c2.set_ylim(1.8, 2.8)
    c2b = c2.twinx()
    m50 = [float(r["metrics/mAP50(B)"]) for r in rows_]
    c2b.plot(ep, m50, color="#212121", lw=2, label="val mAP@50")
    c2b.set_ylabel("mAP@50 на тайлах val"); c2b.set_ylim(0, 0.6)
    be = int(np.argmax(m50))
    c2b.axvline(ep[be], color="#43a047", ls="--")
    c2b.text(ep[be] + 1, 0.05, f"лучшая — {ep[be]}-я\nmAP@50 {m50[be]:.3f}", fontsize=9, color="#43a047")
    h1, l1 = c2.get_legend_handles_labels(); h2, l2 = c2b.get_legend_handles_labels()
    c2.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper right")
    title(c2, 12, "Обучение YOLOv8m", f"{len(ep)} эпох, ранняя остановка (patience 20); CT 153, RTX 5060 Ti, ~1 ч")
    note(c2, RED, "val loss скачет от эпохи к эпохе (2,2–2,6) и заметно выше train, mAP@50 на val — "
                  "от 0,30 до 0,45: val мал и шумный, и ранняя остановка выбирает эпоху почти случайно. "
                  "Аугментации — отражения, поворот 15°, масштаб 0,2, мозаика.", y=-0.15)

    c3 = ax[2][2]
    c3.imshow(crop_rgb(im, x0, y0)); c3.set_xticks([]); c3.set_yticks([])
    pt3, gf3 = dets_on_crop(c3, sel["yolo_ma"], ma, x0, y0, MCOL["yolo_ma"])
    title(c3, 13, "YOLOv8m: находки", f"порог {thr['yolo_ma']['idrid']:.2f} (лучший F1 на val); красное — ложные, жёлтое — пропуск")
    note(c3, RED, f"лучший по F1 порог — всего {thr['yolo_ma']['idrid']:.2f} (IDRiD) и {thr['yolo_ma']['ddr']:.2f} (DDR): "
                  "уверенности не откалиброваны. Часть «ложных» на DDR похожа на неразмеченные МА — "
                  "шум разметки занижает точность.")

    c4 = ax[2][3]
    fx = [float(f) for f in ev.CPM_FPPI]
    for m in METHODS:
        for ds, ls in (("idrid", "-"), ("ddr", "--")):
            v = summ[m][ds]
            c4.plot(fx, [v["froc"][str(f) if str(f) in v["froc"] else str(int(f))] for f in ev.CPM_FPPI],
                    ls, marker="o", ms=3, color=MCOL[m], label=f"{METHODS[m]}, {ds.upper()}: CPM {v['cpm']:.2f}")
    c4.axhspan(0.45, 0.55, color="#43a047", alpha=0.12)
    c4.text(2.2, 0.565, "литература, IDRiD:\nCPM ≈ 0,50", color="#2e7d32", fontsize=9)
    c4.set_xscale("log"); c4.minorticks_off(); c4.set_xticks(fx, ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    c4.set_xlabel("ложных срабатываний на снимок"); c4.set_ylabel("чувствительность"); c4.set_ylim(0, 0.66)
    c4.legend(fontsize=7.8, loc="upper left")
    title(c4, 14, "FROC (test)", "сплошные — IDRiD, пунктир — DDR; CPM = среднее по 7 точкам")
    note(c4, RED, f"по стандартной метрике YOLOv8m — CPM {summ['yolo_ma']['idrid']['cpm']:.2f} на IDRiD против "
                  "≈ 0,50 в литературе (облегчённая FPN, цифру не проверяли). При 1 ложной на снимок находим лишь "
                  f"{summ['yolo_ma']['idrid']['froc']['1']:.0%} МА.", y=-0.15)

    c5 = ax[2][4]
    edges = [0, 8, 11, 14, 18, 100]
    labs = ["<8", "8–11", "11–14", "14–18", "≥18"]
    for j, m in enumerate(("blobs", "yolo_ma")):
        d_all, f_all = [], []
        for ds in test:
            for i in test[ds]:
                _, gf_ = flags([p for p in get(m, i) if p[2] >= thr[m][ds]], i["ma"])
                d_all += [g[2] for g in i["ma"]]; f_all += list(gf_)
        d_all, f_all = np.array(d_all), np.array(f_all)
        rec = [f_all[(d_all >= lo) & (d_all < hi)].mean() for lo, hi in zip(edges, edges[1:])]
        c5.bar(np.arange(5) + (j - 0.5) * 0.38, rec, 0.38, color=MCOL[m], label=METHODS[m])
        if m == "yolo_ma":
            cnt = [int(((d_all >= lo) & (d_all < hi)).sum()) for lo, hi in zip(edges, edges[1:])]
            for i_, (r_, n_) in enumerate(zip(rec, cnt)):
                c5.text(i_ + 0.19, r_ + 0.01, f"n={n_}", ha="center", fontsize=8)
    c5.set_xticks(range(5), labs); c5.set_xlabel("диаметр МА, px (нормированный снимок)")
    c5.set_ylabel("полнота при пороге с val"); c5.set_ylim(0, 1); c5.legend(fontsize=9)
    title(c5, 15, "Полнота по размеру МА", "test IDRiD + DDR вместе")
    note(c5, ORANGE, "мелкие МА (< 8 px) находятся хуже всего, а их много. Варианты: не сжимать снимок, "
                     "вход больше 640, сверхразрешение (MA-YOLO), точечные якоря вместо рамок (GravityNet).", y=-0.15)

    # ─ ряд 4: итоги ─
    ves, bright, (dox, doy) = distractor_maps(im, mask)
    d1 = ax[3][0]
    sc = 800 / max(im.shape[:2])
    small = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    vs = cv2.resize(np.clip(ves, 0, 1), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    small = small * (1 - 0.7 * vs[..., None]) + 0.7 * vs[..., None] * np.array([0.0, 0.85, 1.0])
    d1.imshow(np.clip(small, 0, 1)); d1.set_xticks([]); d1.set_yticks([])
    pr = extra["idrid"]["filter"]["params"]
    n_drop = 0
    for p in sel["yolo_ma"]:
        x, y = int(p[0]), int(p[1])
        drop = ves[y, x] >= pr["ves_max"] or bright[y, x] >= pr["bright_max"] or math.hypot(x - dox, y - doy) <= pr["disc_min_px"]
        n_drop += drop
        d1.add_patch(Circle((x * sc, y * sc), 9 if drop else 4, fill=False, ec="#ff1744" if drop else "#ffeb3b",
                            lw=1.8 if drop else 0.9))
    d1.add_patch(Circle((dox * sc, doy * sc), pr["disc_min_px"] * sc, fill=False, ec="white", ls="--", lw=1.2))
    e = extra["idrid"]
    title(d1, 16, "Фильтр отвлекающих структур", f"голубое — сосуды, пунктир — диск; красное — выкинуто ({n_drop})")
    note(d1, BLUE, f"по идее статьи: убрать находки на сосудах, диске и экссудатах. IDRiD: F1 {e['base']['F1']:.3f} → "
                   f"{e['filter']['F1']:.3f}; DDR — без изменений ({extra['ddr']['base']['F1']:.3f} → "
                   f"{extra['ddr']['filter']['F1']:.3f}). Пороги фильтра — ручная сетка на val.")

    d2 = ax[3][1]
    mx = 0
    for ds, col in (("idrid", "#1e88e5"), ("ddr", "#fb8c00")):
        t_ = extra[ds]["count_thr"]["thr"]
        gt_n = [len(i["ma"]) for i in test[ds]]
        pr_n = [sum(1 for p in get("yolo_ma", i) if p[2] >= t_) for i in test[ds]]
        d2.scatter(gt_n, pr_n, s=14, alpha=0.6, color=col,
                   label=f"{ds.upper()}: r = {extra[ds]['count_thr']['count_r']:.2f}, MAE {extra[ds]['count_thr']['count_mae']:.1f}, "
                         f"±5 % — {extra[ds]['count_thr']['count_acc']:.0%}")
        mx = max(mx, max(gt_n), max(pr_n))
    xx = np.linspace(0, mx, 50)
    d2.plot(xx, xx, color="#424242", lw=1)
    d2.fill_between(xx, xx - np.maximum(1, 0.05 * xx), xx + np.maximum(1, 0.05 * xx), color="#43a047", alpha=0.25)
    d2.set_xlabel("МА по разметке"); d2.set_ylabel("МА найдено (порог под подсчёт)"); d2.legend(fontsize=8.5, loc="upper left")
    title(d2, 17, "Подсчёт МА на снимке (test)", "зелёная полоса — допуск «±5 %» из статьи")
    note(d2, RED, "на IDRiD число МА хорошо коррелирует с разметкой (r = 0,91), но в полосу ±5 % попадает лишь треть "
                  "снимков. На DDR r = 0,59: на снимках без МА модель всё равно что-то находит.", y=-0.15)

    d3 = ax[3][2]
    t_ = thr["yolo_ma"]["ddr"]
    neg = [sum(1 for p in get("yolo_ma", i) if p[2] >= t_) for i in test["ddr"] if not i["ma"]]
    pos = [sum(1 for p in get("yolo_ma", i) if p[2] >= t_) for i in test["ddr"] if i["ma"]]
    bins = np.arange(0, 42, 2)
    d3.hist(np.clip(neg, 0, 40), bins=bins, alpha=0.65, color="#43a047", label=f"без МА ({len(neg)} снимков)")
    d3.hist(np.clip(pos, 0, 40), bins=bins, alpha=0.55, color="#e53935", label=f"с МА ({len(pos)} снимков)")
    d3.set_xlabel("находок YOLOv8m на снимке (порог с val; 40 = «40 и больше»)"); d3.set_ylabel("снимков")
    d3.legend(fontsize=9)
    il = extra["ddr"]["image_level"]
    title(d3, 18, "DDR: снимки без МА", f"уровень снимка: чувствительность {il['sens']:.2f}, специфичность {il['spec']:.2f}")
    note(d3, RED, f"на {1 - il['spec']:.0%} снимков без МА модель находит хотя бы одну «МА» (медиана {int(np.median(neg))}). "
                  "Для скрининга так нельзя: нужен порог по снимку или отдельный классификатор "
                  "«есть/нет ретинопатии».", y=-0.15)

    d4 = ax[3][3]
    lab4 = ["Хаф,\nстатья", "Хаф,\nIDRiD", "Хаф,\nDDR", "YOLOv9,\nстатья", "YOLOv8m,\nIDRiD", "YOLOv8m,\nDDR"]
    val4 = [0.66, summ["cht"]["idrid"]["F1"], summ["cht"]["ddr"]["F1"], 0.845, summ["yolo_ma"]["idrid"]["F1"], summ["yolo_ma"]["ddr"]["F1"]]
    err4 = [0.04, 0, 0, 0.025, 0, 0]
    col4 = ["#bdbdbd", MCOL["cht"], MCOL["cht"], "#bdbdbd", MCOL["yolo_ma"], MCOL["yolo_ma"]]
    d4.bar(range(6), val4, color=col4)
    d4.errorbar([0, 3], [val4[0], val4[3]], yerr=[err4[0], err4[3]], fmt="none", ecolor="#212121", capsize=5)
    for i_, v in enumerate(val4):
        d4.text(i_, v + 0.05 if err4[i_] else v + 0.015, f"{v:.2f}" if not err4[i_] else f"{v - err4[i_]:.2f}–{v + err4[i_]:.2f}",
                ha="center", fontsize=8.5)
    d4.set_xticks(range(6), lab4, fontsize=8.5); d4.set_ylabel("F1"); d4.set_ylim(0, 1)
    title(d4, 19, "Мы против опорной статьи", "Rahim и др., Biomedicines 14(2):359, 2026; серые — их диапазоны")
    note(d4, RED, "их цифры несравнимы и не воспроизводятся: 800 отобранных снимков 768×576, правило сопоставления "
                  "не описано, F1 — диапазоном. Имена снимков в их таблице 4 — из EyePACS, и у половины "
                  "там степень 0 (ретинопатии нет), а в статье на них 5–48 МА.", y=-0.15)

    d5 = ax[3][4]
    xs5 = np.arange(3)
    for j, ds in enumerate(("idrid", "ddr")):
        v = [summ[m][ds]["cpm"] for m in METHODS]
        d5.bar(xs5 + (j - 0.5) * 0.38, v, 0.38, color=["#1e88e5", "#fb8c00"][j], label=f"{ds.upper()} test")
        for i_, vv in enumerate(v):
            d5.text(i_ + (j - 0.5) * 0.38, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=9)
    d5.axhspan(0.45, 0.55, color="#43a047", alpha=0.15)
    d5.text(-0.4, 0.51, "≈ 0,50 — литература, IDRiD", fontsize=9, color="#2e7d32")
    sp = [summ["cht"]["idrid"].get("s_per_img", 0.09), summ["blobs"]["idrid"].get("s_per_img", 0.41), 0.23]
    d5.set_xticks(xs5, [f"{METHODS[m]}\n{t:.2f} с/снимок" for m, t in zip(METHODS, sp)], fontsize=9)
    d5.set_ylabel("CPM"); d5.set_ylim(0, 0.62); d5.legend(fontsize=9, loc="upper left")
    title(d5, 20, "Итог: CPM по методам", "время: Хаф и бустинг — CPU Мака, YOLOv8m — GPU в CT 153")
    note(d5, RED, "порядок методов как на пробоинах: YOLO > классика с обучаемым классификатором > Хаф, "
                  "но до литературы — вдвое. В работе: YOLO26m и YOLOv8m на предобработанном входе "
                  "[0,5R+0,5G, CLAHE(разность), CLAHE(зелёный)].", y=-0.15)

    for r, lab in enumerate(("Данные и масштаб", "Классические методы", "YOLOv8m", "Итоги и сравнение")):
        fig.text(0.012, 0.925 - (r + 0.5) * (0.85 / 4), lab, rotation=90, va="center", ha="center",
                 fontsize=15, fontweight="bold", color="#37474f")
    fig.suptitle("Микроаневризмы на снимках глазного дна: перенос детектора пробоин и известные проблемы",
                 fontsize=20, fontweight="bold", x=0.5, y=0.985)
    fig.text(0.5, 0.955, "Пример — IDRiD_55 (test, 33 МА). Цифры — test официальных разбиений: IDRiD 27 снимков / 1085 МА, "
                         "DDR 225 / 2041. Попадание — центр не дальше max(5 px, диаметр МА).   Красное — проблема, "
                         "подтверждённая замером; оранжевое — риск или гипотеза; синее — что уже проверено.",
             ha="center", fontsize=12, color="#444")
    fig.text(0.045, 0.012,
             "Вопросы к специалисту:  (1) что даст больше всего для CPM — исходное разрешение, вход > 640, точечная/heatmap-детекция "
             "вместо рамок?   (2) как учитывать шум разметки (неразмеченные МА на DDR)?   (3) нормировка масштаба по FOV при "
             "разных камерах — достаточно?   (4) как откалибровать уверенности, чтобы порог для подсчёта и для скрининга был устойчивым?",
             fontsize=12, ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.6", fc="#f5f5f5", ec="#9e9e9e"))
    fig.savefig(args.out, dpi=args.dpi)
    print("готово:", args.out)


if __name__ == "__main__":
    main()
