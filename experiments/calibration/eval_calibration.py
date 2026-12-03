"""Оценка автокалибровки зон мишени по разметке KNSA (очко у каждой пробоины).

Для каждой размеченной пробоины очко, которое даёт калибровка, сравнивается с эталонным
классом датасета. Два правила подсчёта:
  center — по центру пробоины (так считает приложение);
  touch  — пробоина, касающаяся линии, идёт в старшую зону (правило ISSF).

    python eval_calibration.py --data "~/Documents/9. CODE/KNSA-shooting-target" --method app
"""
import argparse
import glob
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shooting_recognition"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration.auto_detect import get_score_from_zones  # noqa: E402
import methods  # noqa: E402


def load_dataset(data_dir: Path):
    names = yaml.safe_load(open(data_dir / "data.yaml"))["names"]
    items = []
    for split in ("train", "valid", "test"):
        for img_path in sorted(glob.glob(str(data_dir / split / "images" / "*"))):
            lbl = Path(img_path.replace("/images/", "/labels/")).with_suffix(".txt")
            holes = []
            for line in open(lbl):
                p = line.split()
                if not p:
                    continue
                name = names[int(p[0])]
                if not name.isdigit():
                    continue  # обобщённый класс «bulletholes» без очка
                xc, yc, w, h = map(float, p[1:5])
                holes.append((int(name), xc, yc, w, h))
            source = re.sub(r"_(jpg|jpeg|png)\.rf\..*$", "", os.path.basename(img_path), flags=re.I)
            items.append({"split": split, "path": img_path, "source": source, "holes": holes})
    return items


def touch_point(x, y, r, zones):
    """Точка края пробоины, ближайшая к центру мишени (по правилу касания)."""
    cx, cy = zones[0]["cx"], zones[0]["cy"]
    d = math.hypot(cx - x, cy - y)
    if d < 1e-6:
        return x, y
    k = min(r, d) / d
    return x + (cx - x) * k, y + (cy - y) * k


def evaluate(items, method_fn, overlay_dir=None):
    rows, per_img = [], []
    for it in items:
        img = cv2.imread(it["path"])
        H, W = img.shape[:2]
        t0 = time.perf_counter()
        calib = method_fn(img)
        dt = (time.perf_counter() - t0) * 1000
        zones = calib["zones"] if calib else []
        gt_sum = pred_c_sum = pred_t_sum = 0
        for score, xc, yc, w, h in it["holes"]:
            x, y, r = xc * W, yc * H, 0.25 * (w * W + h * H)
            pc = get_score_from_zones(x, y, zones) if zones else 0
            pt = get_score_from_zones(*touch_point(x, y, r, zones), zones) if zones else 0
            rows.append({"split": it["split"], "gt": score, "center": pc, "touch": pt})
            gt_sum += score; pred_c_sum += pc; pred_t_sum += pt
        per_img.append({**{k: it[k] for k in ("split", "path", "source")}, "ms": dt,
                        "n": len(it["holes"]), "gt_sum": gt_sum,
                        "err_center": pred_c_sum - gt_sum, "err_touch": pred_t_sum - gt_sum,
                        "calib": calib})
    return rows, per_img


def summarize(rows, per_img, title):
    print(f"\n=== {title} ===")
    print(f"{'выборка':<8}{'фото':>6}{'пробоин':>9}{'правило':>9}{'точно':>8}{'±1':>7}{'MAE':>7}"
          f"{'|ошибка суммы|':>16}{'мс/фото':>9}")
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"]].append(r); groups["все"].append(r)
    imgs = defaultdict(list)
    for p in per_img:
        imgs[p["split"]].append(p); imgs["все"].append(p)
    for g in ("train", "valid", "test", "все"):
        rs = groups[g]
        if not rs:
            continue
        for rule in ("center", "touch"):
            err = np.array([r[rule] - r["gt"] for r in rs])
            sum_err = np.mean([abs(p[f"err_{rule}"]) for p in imgs[g]])
            ms = np.median([p["ms"] for p in imgs[g]])
            print(f"{g:<8}{len(imgs[g]):>6}{len(rs):>9}{rule:>9}{np.mean(err == 0):>8.1%}"
                  f"{np.mean(np.abs(err) <= 1):>7.1%}{np.mean(np.abs(err)):>7.2f}{sum_err:>16.1f}{ms:>9.0f}")


def save_overlays(per_img, out_dir: Path, n_worst=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = sorted(per_img, key=lambda p: -abs(p["err_touch"]))[:n_worst]
    tiles = []
    for p in worst:
        img = cv2.imread(p["path"])
        for z in (p["calib"] or {}).get("zones", []):
            color = (0, 200, 0) if z["score"] >= 7 else (0, 140, 255)
            if "rx" in z:
                cv2.ellipse(img, (int(z["cx"]), int(z["cy"])), (int(z["rx"]), int(z["ry"])),
                            z.get("angle", 0.0), 0, 360, color, 1)
            else:
                cv2.circle(img, (int(z["cx"]), int(z["cy"])), int(z["radius"]), color, 1)
        cv2.putText(img, f"err={p['err_touch']:+d} gt={p['gt_sum']}", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (300, 300)))
    while len(tiles) % 4:
        tiles.append(np.zeros((300, 300, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out_dir / "worst.jpg"), sheet)
    return out_dir / "worst.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", default="app", choices=sorted(methods.METHODS))
    ap.add_argument("--out", default=None, help="папка для картинки с худшими случаями")
    args = ap.parse_args()
    items = load_dataset(Path(os.path.expanduser(args.data)))
    rows, per_img = evaluate(items, methods.METHODS[args.method])
    summarize(rows, per_img, f"метод {args.method}: {len(items)} файлов "
              f"({len({i['source'] for i in items})} уникальных фото)")
    if args.out:
        print("худшие случаи:", save_overlays(per_img, Path(args.out) / args.method))


if __name__ == "__main__":
    main()
