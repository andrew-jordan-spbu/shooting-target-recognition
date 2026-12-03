"""Один крупный снимок: где микроаневризмы (МА) по разметке и что находит YOLOv8m.

Слева — весь нормированный снимок test, справа — увеличенные фрагменты, где больше всего событий.
Зелёный круг — МА найдена, жёлтый — пропущена, красный квадрат — находка без МА в разметке.
Сопоставление и порог — как в eval_ma.py (порог — лучший F1 на val этого датасета).

    ../../.venv-exp/bin/python ma_gt_vs_pred.py --id idrid/IDRiD_55
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MED = HERE.parent / "medical"
sys.path.insert(0, str(MED))
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import eval_ma as ev  # noqa: E402
from ma_overview import flags  # noqa: E402

GREEN, YELLOW, RED = "#00e676", "#ffd600", "#ff1744"


def enhance(img):
    """Display only: CLAHE on L (the model sees the raw pixels)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def draw(ax, gts, gfound, dets, dtp, x0=0, y0=0, s=1.0, lw=1.4, pad=7):
    for (x, y, d), f in zip(gts, gfound):
        ax.add_patch(Circle(((x - x0) * s, (y - y0) * s), (d / 2 + pad) * s, fill=False,
                            ec=GREEN if f else YELLOW, lw=lw, ls="-" if f else (0, (3, 1.5))))
    for (x, y, *_), tp in zip(dets, dtp):
        if not tp:
            r = 8 * s
            ax.add_patch(Rectangle(((x - x0) * s - r, (y - y0) * s - r), 2 * r, 2 * r, fill=False, ec=RED, lw=lw))


def pick_windows(points, shape, size, n):
    """Greedy non-overlapping windows with the most events (TP + FN + FP)."""
    pts = np.array(points, float)
    chosen = []
    for _ in range(n):
        best, bc = None, 0
        for x, y in pts:
            wx = int(np.clip(x - size / 2, 0, shape[1] - size))
            wy = int(np.clip(y - size / 2, 0, shape[0] - size))
            if any(abs(wx - cx) < size and abs(wy - cy) < size for cx, cy in chosen):
                continue
            c = int(np.sum((pts[:, 0] >= wx) & (pts[:, 0] < wx + size) & (pts[:, 1] >= wy) & (pts[:, 1] < wy + size)))
            if c > bc:
                best, bc = (wx, wy), c
        if best is None:
            break
        chosen.append(best)
    return chosen


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--id", default="idrid/IDRiD_55")
    a.add_argument("--zoom", type=int, default=280, help="side of a zoomed window, px of the normalised image")
    a.add_argument("--out", default=None)
    a.add_argument("--dpi", type=int, default=130)
    args = a.parse_args()
    os.chdir(MED)
    items = {i["id"]: i for i in json.load(open("data/norm/index.json"))}
    it = items[args.id]
    ds = it["ds"]
    DS = {"idrid": "IDRiD", "ddr": "DDR"}[ds]
    thr = json.load(open("results/summary.json"))["yolo_ma"][ds]["thr"]
    dets = [p for p in json.load(open("results/preds_yolo_ma.json")).get(it["id"], []) if p[2] >= thr]
    gts = it["ma"]
    im, mask = ev.load(it)
    dtp, gf = flags(dets, gts)
    n_tp, n_fn, n_fp = int(gf.sum()), int((~gf).sum()), int((~dtp).sum())
    P = n_tp / max(n_tp + n_fp, 1); R = n_tp / max(len(gts), 1)
    F1 = 2 * P * R / max(P + R, 1e-9)
    rgb = enhance(im)

    events = [g[:2] for g in gts] + [d[:2] for d, t in zip(dets, dtp) if not t]
    wins = pick_windows(events, im.shape, args.zoom, 6)

    fig = plt.figure(figsize=(30, 17.5))
    gs = fig.add_gridspec(3, 4, width_ratios=[1.45, 1.45, 1, 1], left=0.01, right=0.995, top=0.9, bottom=0.04,
                          wspace=0.04, hspace=0.12)
    big = fig.add_subplot(gs[:, :2])
    big.imshow(rgb); big.set_xticks([]); big.set_yticks([])
    draw(big, gts, gf, dets, dtp, lw=1.6, pad=9)
    for k, (wx, wy) in enumerate(wins, 1):
        big.add_patch(Rectangle((wx, wy), args.zoom, args.zoom, fill=False, ec="white", lw=1.8, ls="--"))
        big.text(wx + 6, wy + 6, str(k), color="black", fontsize=15, fontweight="bold", va="top",
                 bbox=dict(fc="white", ec="none", pad=1.5))
    big.set_title(f"{it['id'].split('/')[1]} ({DS} test), нормированный снимок {im.shape[1]}×{im.shape[0]} — "
                  f"весь снимок", fontsize=15, loc="left")
    for k, (wx, wy) in enumerate(wins, 1):
        ax = fig.add_subplot(gs[(k - 1) // 2, 2 + (k - 1) % 2])
        ax.imshow(rgb[wy:wy + args.zoom, wx:wx + args.zoom]); ax.set_xticks([]); ax.set_yticks([])
        draw(ax, gts, gf, dets, dtp, wx, wy, lw=2.4, pad=6)
        ax.set_xlim(0, args.zoom); ax.set_ylim(args.zoom, 0)
        inside = lambda x, y: wx <= x < wx + args.zoom and wy <= y < wy + args.zoom  # noqa: E731
        c_tp = sum(1 for g, f in zip(gts, gf) if f and inside(g[0], g[1]))
        c_fn = sum(1 for g, f in zip(gts, gf) if not f and inside(g[0], g[1]))
        c_fp = sum(1 for d, t in zip(dets, dtp) if not t and inside(d[0], d[1]))
        ax.set_title(f"{k}.  найдено {c_tp} · пропущено {c_fn} · ложных {c_fp}", fontsize=13, loc="left")
        for sp in ax.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(2)

    fig.suptitle("Микроаневризмы: где они на самом деле и что находит YOLOv8m", fontsize=24, fontweight="bold",
                 x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.935,
             f"По разметке {len(gts)} МА. Модель при пороге {thr:.2f} (лучший F1 на val {DS}): найдено {n_tp}, "
             f"пропущено {n_fn}, ложных находок {n_fp}  →  точность {P:.2f}, полнота {R:.2f}, F1 {F1:.2f}.   "
             "Попадание — центр находки не дальше max(5 px, диаметр МА). Контраст снимка усилен только для показа.",
             fontsize=14, color="#333")
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=16, mfc="none", mec=GREEN, mew=2.5, label="МА по разметке — модель нашла"),
        Line2D([], [], marker="o", ls="none", ms=16, mfc="none", mec=YELLOW, mew=2.5, label="МА по разметке — модель пропустила"),
        Line2D([], [], marker="s", ls="none", ms=14, mfc="none", mec=RED, mew=2.5, label="находка модели, которой нет в разметке"),
    ], loc="lower left", ncol=3, fontsize=14, frameon=False, bbox_to_anchor=(0.01, -0.005))
    out = args.out or str(HERE / f"ma_gt_vs_pred_{it['id'].split('/')[1]}.png")
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print("готово:", out, f"TP {n_tp} FN {n_fn} FP {n_fp} F1 {F1:.3f}")


if __name__ == "__main__":
    main()
