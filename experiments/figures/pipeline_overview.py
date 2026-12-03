"""Обзорная схема конвейера «фото мишени → калибровка → пробоины → очки» с проблемами на панелях.

Для показа специалисту по CV: 20 пронумерованных панелей на одном реальном фото BAT test
и агрегированные метрики по всему BAT test (113 фото, 599 пробоин). Красная плашка — проблема,
подтверждённая замером; оранжевая — риск или гипотеза.

    ../../.venv-exp/bin/python pipeline_overview.py            # → pipeline_overview.png
"""
import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, Patch, Circle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "shooting_recognition"))
sys.path.insert(0, str(HERE.parent / "calibration"))
sys.path.insert(0, str(HERE.parent / "holes"))
import holes_classic as HC  # noqa: E402
from calibration import black_ellipse as BE  # noqa: E402
from calibration.auto_detect import get_score_from_zones, get_score_touch_rule  # noqa: E402
from eval_calibration import load_dataset  # noqa: E402
from eval_holes import gt_holes, match  # noqa: E402

BAT = Path.home() / "Documents/9. CODE/Project-BAT-v30"
SAMPLE = "20230517_101641"
CONF = 0.35
RATIOS = BE.TEMPLATES[BE.DEFAULT_TEMPLATE]          # {zone: outer radius in bull radii}
BOUNDS = np.array(sorted(RATIOS.values()))

RED = ("#fdecea", "#c0392b", "Проблема")
ORANGE = ("#fff4dc", "#c27c0e", "Риск")
BLUE = ("#eaf2fb", "#2e6da4", "Как сейчас")


# ── данные ───────────────────────────────────────────────────────────────
def calib_internals(frame):
    """Copy of black_ellipse.find_black_ellipse that keeps the intermediate images."""
    h, w = frame.shape[:2]
    flat = BE._flat_gray(frame)
    thr, dark = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(0.012 * min(h, w)) | 1)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    edges = cv2.Canny(cv2.GaussianBlur(flat, (3, 3), 0), 40, 120)
    k2 = max(7, int(0.025 * min(h, w)) | 1)
    masks = [cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
             for ko in (5, k2)]
    cands = []
    for mi, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            cand = BE._candidate(c, h, w)
            if cand is not None:
                cand["mask"] = mi
                cand["contour"] = c
                cands.append(cand)
    cands.sort(key=lambda d: -d["shape"] * math.sqrt(d["area"]))
    top = cands[:10]
    for d in top:
        d["support"] = BE._concentric_support(edges, d["ell"])
        d["score"] = d["shape"] * math.sqrt(d["area"]) * (0.05 + d["support"])
    best = max(top, key=lambda d: d["score"]) if top else None
    return {"flat": flat, "otsu": thr, "dark": dark, "edges": edges, "masks": masks, "k2": k2,
            "cands": top, "best": best}


def support_profile(edges, ell):
    h, w = edges.shape
    dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    out = []
    for k in BE._SUPPORT_RHO:
        x, y = BE._ellipse_points(ell, k)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        out.append(0.0 if inside.mean() < 0.5 else
                   float(np.mean(dil[y[inside].astype(int), x[inside].astype(int)] > 0)) * inside.mean())
    return np.array(out)


def rectify(img, ell, size=360, R0=None):
    """Affine map: bull ellipse → circle of radius R0 in the centre of a size×size image."""
    (cx, cy), (d1, d2), ang = ell
    R0 = R0 or size / 2 / 2.75
    t = math.radians(ang)
    rot = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    A = np.diag([R0 / (d1 / 2), R0 / (d2 / 2)]) @ rot
    off = np.array([size / 2, size / 2]) - A @ np.array([cx, cy])
    M = np.hstack([A, off[:, None]]).astype(np.float32)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255) if img.ndim == 3 else 255), R0


def radial_profiles(flat_rect, R0, size):
    rho = np.arange(0.05, 2.85, 0.005)
    out = {}
    for name, c in (("↗", 45), ("↖", 135), ("↙", 225), ("↘", 315)):
        ang = np.radians(np.arange(c - 30, c + 31, 2))
        xs = size / 2 + np.outer(rho * R0, np.cos(ang))
        ys = size / 2 - np.outer(rho * R0, np.sin(ang))
        v = cv2.remap(flat_rect.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
        out[name] = np.median(v, axis=1)
    return rho, out


def ring_offsets(rho, prof):
    """Offset of the measured dark ring line from the template, per sector, for zones 6…1 (outside the bull)."""
    res = {}
    for n in (6, 5, 4, 3, 2, 1):
        r = RATIOS[n]
        sel = np.abs(rho - r) < 0.09
        res[n] = {s: float(rho[sel][np.argmin(p[sel])] - r) for s, p in prof.items()}
    return res


def zones_of(ell):
    (cx, cy), (d1, d2), ang = ell
    return [{"score": n, "cx": cx, "cy": cy, "rx": d1 / 2 * RATIOS[n], "ry": d2 / 2 * RATIOS[n], "angle": ang}
            for n in sorted(RATIOS, reverse=True)]


def yolo_boxes(preds, name):
    out = []
    for x1, y1, x2, y2, c in preds.get(name, {}).get("boxes", []):
        out.append(((x1 + x2) / 2, (y1 + y2) / 2, float(c), 0.25 * ((x2 - x1) + (y2 - y1)), (x1, y1, x2, y2)))
    return out


def collect(preds):
    """Aggregates over BAT test: calibration score errors, DoH candidate recall, YOLO P/R vs threshold."""
    items = [i for i in load_dataset(BAT) if i["split"] == "test"]
    st = {"n_img": len(items), "no_bull": 0, "holes": [], "per_img": [], "cand_found": 0, "cand_total": 0,
          "n_cands": [], "yolo": []}
    for it in items:
        img = cv2.imread(it["path"])
        H, W = img.shape[:2]
        gts = gt_holes(it, W, H)
        name = Path(it["path"]).name
        st["yolo"].append((name, gts))
        found = BE.find_black_ellipse(img)
        if found is None or found[1] < BE._MIN_SHAPE:
            st["no_bull"] += 1
            st["per_img"].append({"path": it["path"], "ok": 0, "n": len(gts), "ell": None})
            continue
        ell = found[0]
        zones = zones_of(ell)
        R = math.sqrt(ell[1][0] * ell[1][1]) / 2
        ok = 0
        for x, y, _, r, s in gts:
            p_touch = get_score_touch_rule(x, y, r, zones)
            p_center = get_score_from_zones(x, y, zones)
            rho = BE.norm_radius(x, y, ell)
            d = float(np.min(np.abs(BOUNDS - rho)) / max(r / R, 1e-6))
            st["holes"].append({"gt": s, "touch": p_touch, "center": p_center, "d": d})
            ok += p_touch == s
        st["per_img"].append({"path": it["path"], "ok": ok, "n": len(gts), "ell": ell})
        prep = HC.prepare(img)
        cands = HC.candidates(prep) if prep else []
        st["n_cands"].append(len(cands))
        used = set()
        for c in cands:
            for j, g in enumerate(gts):
                if j not in used and math.hypot(c["x"] / prep["k"] - g[0], c["y"] / prep["k"] - g[1]) <= g[2]:
                    used.add(j)
                    break
        st["cand_found"] += len(used)
        st["cand_total"] += len(gts)
    # YOLO P/R/F1 vs threshold
    thrs = np.round(np.arange(0.05, 0.86, 0.01), 2)
    allres, n_gt = [], 0
    for name, gts in st["yolo"]:
        res, _ = match([(x, y, c) for x, y, c, _, _ in yolo_boxes(preds, name)], gts)
        allres += res
        n_gt += len(gts)
    conf = np.array([c for c, _ in allres])
    tp = np.array([ok for _, ok in allres])
    P, Rr, F = [], [], []
    for t in thrs:
        m = conf >= t
        a, b = tp[m].sum(), (~tp[m]).sum()
        p, r = a / max(a + b, 1), a / max(n_gt, 1)
        P.append(p); Rr.append(r); F.append(2 * p * r / max(p + r, 1e-9))
    st["pr"] = {"thr": thrs, "P": np.array(P), "R": np.array(Rr), "F1": np.array(F), "conf": conf, "tp": tp,
                "n_gt": n_gt}
    return st


# ── оформление ───────────────────────────────────────────────────────────
def note(ax, kind, text, width=56, y=-0.035):
    face, edge, label = kind
    body = "\n".join(textwrap.fill(p, width) for p in f"{label}: {text}".split("\n"))
    ax.text(0.0, y, body, transform=ax.transAxes, va="top", ha="left", fontsize=9.3, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.45", fc=face, ec=edge, lw=1.3), zorder=10, clip_on=False)


def title(ax, n, head, sub):
    ax.set_title(f"{n}. {head}", loc="left", fontsize=12.5, fontweight="bold", pad=19)
    ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=8.8, color="#555", va="bottom", ha="left")


def show(ax, img, gray=False):
    ax.imshow(img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray" if gray else None)
    ax.set_xticks([]); ax.set_yticks([])


def draw_zones(ax, ell, lw=0.9, color="#ff8c00", alpha=0.9, labels=False):
    (cx, cy), (d1, d2), ang = ell
    for n, r in RATIOS.items():
        ax.add_patch(Ellipse((cx, cy), d1 * r, d2 * r, angle=ang, fill=False, ec=color, lw=lw, alpha=alpha))
    ax.add_patch(Ellipse((cx, cy), d1, d2, angle=ang, fill=False, ec="#00c853", lw=lw * 1.8))
    ax.plot(cx, cy, "+", color="#00c853", ms=10, mew=2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(HERE / "pipeline_overview.png"))
    a.add_argument("--dpi", type=int, default=110)
    args = a.parse_args()

    preds = json.load(open(HERE.parent / "holes" / "preds_yolo_bat.json"))
    summary = json.load(open(HERE.parent / "holes" / "results" / "summary.json"))
    bench = {k: json.load(open(HERE.parent / "benchmark" / f"{k}_yolov8m_bat_20230517_101641.json"))
             for k in ("mac_mps", "ct_cuda")}

    print("сбор статистики по BAT test…")
    st = collect(preds)
    item = next(i for i in load_dataset(BAT) if i["split"] == "test" and SAMPLE in i["path"])
    img = cv2.imread(item["path"])
    H, W = img.shape[:2]
    gts = gt_holes(item, W, H)
    ci = calib_internals(img)
    ell = ci["best"]["ell"]
    zones = zones_of(ell)
    R = math.sqrt(ell[1][0] * ell[1][1]) / 2
    yb = [b for b in yolo_boxes(preds, Path(item["path"]).name) if b[2] >= CONF]

    fig = plt.figure(figsize=(27, 27))
    gs = fig.add_gridspec(4, 5, left=0.045, right=0.99, top=0.925, bottom=0.1, wspace=0.16, hspace=0.78)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(5)] for r in range(4)]

    # ─ ряд 1 ─
    a1 = ax[0][0]; show(a1, img)
    for x, y, _, r, s in gts:
        a1.add_patch(Circle((x, y), r * 1.6, fill=False, ec="#00e676", lw=1.4))
    title(a1, 1, "Исходный кадр", "BAT test, 640×640 после Roboflow; зелёные — разметка (5 пробоин)")
    hole_d = np.median([2 * g[3] for g in gts])
    note(a1, RED, f"фото с телефона под углом, фон — трава/пол/стол. Roboflow ужал кадры до 640×640: "
                  f"радиус яблока ≈ {R:.0f} px, зона «10» ≈ {RATIOS[10] * R:.0f} px радиусом, пробоина ≈ {hole_d:.0f} px. "
                  "Мишени разных типов (ISSF, GvM, Sorakel).")

    a2 = ax[0][1]; show(a2, ci["flat"], gray=True)
    title(a2, 2, "Выравнивание освещения", "_flat_gray: серое / GaussianBlur(σ = 0,08·max(h,w)) · 128")
    note(a2, ORANGE, "одно глобальное деление на сильно размытый фон (σ = 8 % кадра). Резкие блики, "
                     "сгибы листа и тень от руки остаются и потом мешают порогу.")

    a3 = ax[0][2]
    a3.hist(ci["flat"].ravel(), bins=128, color="#607d8b")
    a3.axvline(ci["otsu"], color="#c0392b", lw=2, ls="--")
    a3.text(ci["otsu"] + 3, a3.get_ylim()[1] * 0.85, f"порог Отсу = {ci['otsu']:.0f}", color="#c0392b", fontsize=10)
    a3.set_yscale("log"); a3.set_xlabel("яркость после выравнивания"); a3.set_ylabel("пикселей (лог.)")
    title(a3, 3, "Гистограмма и порог", "cv2.threshold(OTSU) по всему кадру → «тёмное»")
    note(a3, RED, "глобальный порог. На тёмном фоне (пол, трава, стол) яблоко склеивается с фоном "
                  "в одну область — из-за этого пришлось вводить вторую маску (панель 4). "
                  "Пороговое решение, а не обучаемое.", y=-0.15)

    a4 = ax[0][3]
    vis = np.full((H, W, 3), 255, np.uint8)
    vis[ci["dark"] > 0] = (150, 150, 150)
    vis[ci["masks"][0] > 0] = (110, 170, 235)
    vis[(ci["masks"][1] > 0)] = (235, 130, 50)
    show(a4, vis[:, :, ::-1])
    a4.legend(handles=[Patch(fc="#969696", label="тёмное (Отсу + закрытие)"),
                       Patch(fc="#6eaaeb", label="раскрытие 5 px"),
                       Patch(fc="#eb8232", label=f"раскрытие {ci['k2']} px (2,5 % кадра)")],
              loc="lower left", fontsize=8.5, framealpha=0.9)
    title(a4, 4, "Две маски морфологии", "слабое раскрытие сохраняет контур, сильное отрывает яблоко от колец")
    note(a4, ORANGE, "размеры ядер подобраны вручную. Пробоины и цифры на краю яблока «выгрызают» "
                     "контур — спасает робастная подгонка эллипса (3 итерации с отбросом выбросов).")

    a5 = ax[0][4]; show(a5, img)
    for d in sorted(ci["cands"], key=lambda d: d["score"]):
        best = d is ci["best"]
        (cx, cy), (d1, d2), ang = d["ell"]
        a5.add_patch(Ellipse((cx, cy), d1, d2, angle=ang, fill=False, ec="#00c853" if best else "#ff6d00",
                             lw=2.5 if best else 1.2, ls="-" if best else "--"))
        a5.text(cx + d1 / 2, cy - d2 / 2, f"форма {d['shape']:.2f}\nкольца {d['support']:.2f}", fontsize=8,
                color="white", bbox=dict(fc="#00c853" if best else "#ff6d00", ec="none", alpha=0.85, pad=1.5))
    title(a5, 5, "Кандидаты на яблоко", f"{len(ci['cands'])} контуров; ранг = форма·√площадь·(0,05 + поддержка колец)")
    note(a5, ORANGE, "выбор по ручной эвристике; порог формы 0,85, площадь ≥ 0,4 % кадра, оси ≥ 0,3. "
                     "Если в кадре две мишени — берётся одна, вторая молча игнорируется.")

    # ─ ряд 2 ─
    b1 = ax[1][0]
    show(b1, 255 - ci["edges"], gray=True)
    prof = support_profile(ci["edges"], ell)
    cmap = plt.get_cmap("viridis")
    (cx, cy), (d1, d2), ang = ell
    for k, v in zip(BE._SUPPORT_RHO[::2], prof[::2]):
        b1.add_patch(Ellipse((cx, cy), d1 * k, d2 * k, angle=ang, fill=False, ec=cmap(min(v / 0.8, 1)), lw=1.1, alpha=0.9))
    title(b1, 6, "Поддержка колец (Canny)", f"доля граней на 41 подобном эллипсе 1,08–2,7 R; итог {ci['best']['support']:.2f}")
    note(b1, ORANGE, "проверка предполагает, что кольца — подобные эллипсы с тем же центром. "
                     "При перспективе это не так, поэтому на сильных наклонах поддержка падает "
                     "и выигрывает ложный кандидат (логотип, тёмный пол).")

    b2 = ax[1][1]; show(b2, img); draw_zones(b2, ell)
    title(b2, 7, "Эллипс яблока + шаблон зон", "detect_by_bull: зоны = подобные эллипсы, r(n) = (5,75 + 8·(10−n)) / 29,75 R")
    note(b2, ORANGE, "по одному эллипсу восстанавливается только аффинная модель (5 параметров), а не гомография (8). "
                  "При сильном наклоне центр колец на снимке смещается от центра яблока, внешние зоны «уезжают». "
                  "Шаблон один — ISSF 10 м пистолет; для винтовочных и прочих мишеней пропорции не те.")

    rect, R0 = rectify(img, ell)
    flat_rect, _ = rectify(ci["flat"], ell)
    b3 = ax[1][2]; show(b3, rect)
    for r in RATIOS.values():
        b3.add_patch(Circle((180, 180), R0 * r, fill=False, ec="#e53935", lw=0.9, ls="--"))
    b3.add_patch(Circle((180, 180), R0, fill=False, ec="#00c853", lw=1.5))
    title(b3, 8, "Выпрямление по эллипсу", "аффинное: эллипс яблока → окружность; красное — шаблон")
    note(b3, ORANGE, "на этом фото (умеренный наклон) шаблон после выпрямления ложится на кольца. При сильном "
                     "наклоне аффинной модели не хватает: нужна гомография — по 2+ кольцам, углам листа или "
                     "ключевым точкам. Сейчас это никак не контролируется.")

    rho, profs = radial_profiles(flat_rect, R0, 360)
    offs = ring_offsets(rho, profs)
    b4 = ax[1][3]
    cols = {"↗": "#1e88e5", "↖": "#43a047", "↙": "#fb8c00", "↘": "#8e24aa"}
    for s, p in profs.items():
        b4.plot(rho, p, color=cols[s], lw=1.1, label=f"сектор {s}")
    for r in RATIOS.values():
        b4.axvline(r, color="#e53935", lw=0.8, ls="--")
    b4.axvline(1, color="#00c853", lw=1.4)
    b4.set_xlim(0.9, 2.8); b4.set_xlabel("расстояние от центра, радиусы яблока"); b4.set_ylabel("медиана яркости")
    b4.legend(fontsize=8.5, loc="lower right")
    max_off = max(abs(v) for z in offs.values() for v in z.values())
    title(b4, 9, "Профиль колец против шаблона", "минимумы яркости = линии колец; красное — где их ждёт шаблон")
    note(b4, ORANGE, f"здесь линии зон 6…1 отстоят от шаблона не больше чем на {max_off:.2f} R (≈ {max_off * R:.0f} px "
                     f"при ширине зоны ≈ {8 / 29.75 * R:.0f} px). Но шаблон не уточняется по найденным линиям: "
                     "кольца видны, а в модели используется только край яблока.", y=-0.15)

    b5 = ax[1][4]
    many = [p for p in st["per_img"] if p["n"] >= 3]
    bad = [max([p for p in many if p["ell"] is None], key=lambda p: p["n"]),      # bull not found
           min([p for p in many if p["ell"] is not None], key=lambda p: p["ok"] / p["n"])]  # wrong zones
    tiles = []
    for p in bad:
        im = cv2.imread(p["path"])
        g = gt_holes(next(i for i in load_dataset(BAT) if i["path"] == p["path"]), im.shape[1], im.shape[0])
        if p["ell"] is not None:
            (ex, ey), (e1, e2), ea = p["ell"]
            for r in RATIOS.values():
                cv2.ellipse(im, ((ex, ey), (e1 * r, e2 * r), ea), (0, 140, 255), 1)
            cv2.ellipse(im, p["ell"], (0, 200, 80), 2)
            zz = zones_of(p["ell"])
            for x, y, _, r, s in g:
                ps = get_score_touch_rule(x, y, r, zz)
                col = (60, 200, 60) if ps == s else (40, 40, 230)
                cv2.circle(im, (int(x), int(y)), int(r * 2.2), col, 2)
        tiles.append(cv2.resize(im, (320, 320)))
    show(b5, np.hstack(tiles) if len(tiles) == 2 else tiles[0])
    for i, p in enumerate(bad):
        lab = "яблоко не найдено" if p["ell"] is None else f"верно {p['ok']} из {p['n']}: две мишени"
        b5.text(i * 320 + 8, 22 if i == 0 else 300, lab, color="white", fontsize=9,
                bbox=dict(fc="#c0392b", ec="none", pad=1.5))
    hs = st["holes"]
    ex_t = np.mean([h["touch"] == h["gt"] for h in hs]); pm1 = np.mean([abs(h["touch"] - h["gt"]) <= 1 for h in hs])
    title(b5, 10, "Худшие фото калибровки", "зоны — оранжевым; очко верно / неверно — зелёный / красный")
    note(b5, RED, f"яблоко не найдено на {st['no_bull']} из {st['n_img']} фото BAT test — тогда работает запасной "
                  f"метод по кольцам (~1 с, хуже). Где яблоко найдено, очко точно у {ex_t:.1%} пробоин, ±1 — {pm1:.1%}; "
                  "вместе с запасным методом — 81,5 % и 92,5 %. Сбои: две мишени, яблоко сливается с тёмным фоном.")

    # ─ ряд 3 ─
    prep = HC.prepare(img)
    k = prep["k"]
    flat_s = BE._flat_gray(prep["img"]).astype(np.float32)
    best = np.full(flat_s.shape, -np.inf, np.float32)
    for s in HC.SIGMAS:
        hxx, hyy, hxy = HC._hessian(flat_s, s)
        best = np.maximum(best, (hxx * hyy - hxy * hxy) / 100.0)
    c1 = ax[2][0]
    c1.imshow(np.clip(best, 0, 8), cmap="magma"); c1.set_xticks([]); c1.set_yticks([])
    title(c1, 11, "Карта DoH (классика)", f"кадр ×{k:.2f} → R яблока = 60 px; max по σ ∈ {HC.SIGMAS}")
    note(c1, ORANGE, "детерминант Гессиана откликается на пробоины, но и на цифры, пересечения линий, "
                     "отверстия для подвеса. Нормировка масштаба берётся из калибровки: ошибка эллипса ломает и поиск пробоин.")

    cands = HC.candidates(prep)
    c2 = ax[2][1]; show(c2, prep["img"])
    gts_s = [(g[0] * k, g[1] * k, g[2] * k) for g in gts]
    used = set(); n_tp = 0
    for c in cands:
        hit = None
        for j, g in enumerate(gts_s):
            if j not in used and math.hypot(c["x"] - g[0], c["y"] - g[1]) <= g[2]:
                hit = j; used.add(j); break
        if hit is None:
            c2.plot(c["x"], c["y"], ".", color="#ff1744", ms=2.2)
        else:
            n_tp += 1
            c2.add_patch(Circle((c["x"], c["y"]), c["r"] * 1.8, fill=False, ec="#00e676", lw=1.6))
    cr = st["cand_found"] / max(st["cand_total"], 1)
    title(c2, 12, "Кандидаты DoH", f"{len(cands)} кандидатов, из них на пробоинах {n_tp} (зелёные)")
    note(c2, RED, f"на BAT test кандидаты покрывают {cr:.1%} пробоин — это потолок полноты классики. "
                  f"Обычно упираемся в предел {int(np.median(st['n_cands']))} кандидатов на фото при ~5 пробоинах: "
                  "классификатор должен отсеять > 98 % мусора.")

    imp = summary["importance"][:12][::-1]
    c3 = ax[2][2]
    c3.barh([n for n, _ in imp], [v for _, v in imp], color="#78909c")
    c3.set_xlabel("важность признака")
    c3.tick_params(axis="y", labelsize=9)
    clf = {(s["dataset"], s["method"].split(",")[0]): s for s in summary["summary"]}
    title(c3, 13, "Признаки кандидата", "25 ручных признаков (норм. на R) + 121 пиксель фрагмента 11×11 (px0…px120)")
    note(c3, ORANGE, "главные признаки — сила отклика и положение относительно колец, то есть классика "
                     "опирается на калибровку. Итог: F1 0,80 против 0,97 у YOLOv8m на BAT test "
                     "и в 3 раза медленнее — развивать её дальше, по-видимому, нет смысла.", y=-0.15)

    c4 = ax[2][3]; show(c4, img)
    res_s, _ = match([(x, y, c) for x, y, c, _, _ in yb], gts)
    for (x, y, c, r, (x1, y1, x2, y2)), (_, ok) in zip(sorted(yb, key=lambda t: -t[2]), res_s):
        col = "#00e676" if ok else "#ff1744"
        c4.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.6))
        c4.text(x2 + 2, y1, f"{c:.2f}", color="white", fontsize=8.5, bbox=dict(fc=col, ec="none", pad=1, alpha=0.85))
    s_y = clf[("BAT", "YOLOv8m")]
    title(c4, 14, "YOLOv8m: пробоины", f"порог {CONF}; уверенности 0,81–0,84; 1 класс «bulletholes»")
    note(c4, ORANGE, f"на BAT test {s_y['FP']} ложных и {round(s_y['TP'] / s_y['R']) - s_y['TP']} пропущенных из "
                     f"{round(s_y['TP'] / s_y['R'])}. Нет класса «дуплет» (две пули в одно отверстие) — сумма "
                     "занижается; радиус пробоины не предсказывается, его даёт рамка.")

    pr = st["pr"]
    c5 = ax[2][4]
    c5.plot(pr["thr"], pr["P"], color="#1e88e5", label="точность")
    c5.plot(pr["thr"], pr["R"], color="#43a047", label="полнота")
    c5.plot(pr["thr"], pr["F1"], color="#212121", lw=2, label="F1")
    c5.axvline(CONF, color="#c0392b", ls="--", lw=1.4)
    c5.axvspan(0.33, 0.41, color="#c0392b", alpha=0.12)
    near = int(np.sum((pr["conf"] >= 0.3) & (pr["conf"] < 0.45)))
    c5.text(CONF + 0.01, 0.62, f"порог {CONF}\n{near} рамок с\nуверенностью 0,30–0,45", fontsize=9, color="#c0392b")
    c5.set_ylim(0.55, 1.0); c5.set_xlabel("порог уверенности"); c5.legend(fontsize=9, loc="lower left")
    title(c5, 15, "Порог уверенности (BAT test)", f"F1 при {CONF}: {pr['F1'][np.argmin(np.abs(pr['thr'] - CONF))]:.3f}")
    note(c5, RED, "пограничные рамки (0,39–0,40 на MPS) на CUDA получают < 0,35 — набор пробоин и сумма "
                  "зависят от железа. Порог общий для всех мишеней и освещений, калибровки уверенностей нет.", y=-0.15)

    # ─ ряд 4 ─
    def dist_line(x, y, r):
        return float(np.min(np.abs(BOUNDS - BE.norm_radius(x, y, ell))) / (r / R))
    x, y, c, r, _ = min(yb, key=lambda b: dist_line(b[0], b[1], b[3]))
    pad = 26
    x0, y0 = int(x) - pad, int(y) - pad
    crop = img[max(0, y0):y0 + 2 * pad, max(0, x0):x0 + 2 * pad]
    d1_ = ax[3][0]; show(d1_, crop)
    (cx, cy), (e1, e2), ang = ell
    for n, rr in RATIOS.items():
        d1_.add_patch(Ellipse((cx - x0, cy - y0), e1 * rr, e2 * rr, angle=ang, fill=False, ec="#ff8c00", lw=1.5))
    d1_.add_patch(Circle((x - x0, y - y0), r, fill=False, ec="#2979ff", lw=2))
    dd = math.hypot(cx - x, cy - y); tx, ty = x + (cx - x) * r / dd, y + (cy - y) * r / dd
    d1_.plot([x - x0, tx - x0], [y - y0, ty - y0], color="#2979ff", lw=1.5)
    d1_.plot(tx - x0, ty - y0, "o", color="#d50000", ms=7)
    d1_.set_xlim(0, crop.shape[1]); d1_.set_ylim(crop.shape[0], 0)
    sc_c, sc_t = get_score_from_zones(x, y, zones), get_score_touch_rule(x, y, r, zones)
    title(d1_, 16, "Правило касания (увеличено)", f"по центру: {sc_c}, по касанию: {sc_t}; синее — r = 0,25·(w+h) рамки")
    note(d1_, RED, "радиус пробоины берётся из рамки YOLO, а не из калибра пули (4,5 мм → в радиусах яблока). "
                   "Точка касания ищется в пикселях кадра вдоль прямой к центру, без учёта перспективы. "
                   "Ошибка рамки на 1–2 px меняет очко.")

    d2 = ax[3][1]
    bins = [0, 0.5, 1, 1.5, 2.5, 99]
    labels = ["<0,5", "0,5–1", "1–1,5", "1,5–2,5", ">2,5"]
    dv = np.array([h["d"] for h in hs]); err = np.array([h["touch"] != h["gt"] for h in hs])
    errc = np.array([h["center"] != h["gt"] for h in hs])
    rate = [err[(dv >= lo) & (dv < hi)].mean() if ((dv >= lo) & (dv < hi)).any() else 0 for lo, hi in zip(bins, bins[1:])]
    ratec = [errc[(dv >= lo) & (dv < hi)].mean() if ((dv >= lo) & (dv < hi)).any() else 0 for lo, hi in zip(bins, bins[1:])]
    cnt = [int(((dv >= lo) & (dv < hi)).sum()) for lo, hi in zip(bins, bins[1:])]
    xx = np.arange(len(labels))
    d2.bar(xx - 0.2, ratec, 0.4, color="#b0bec5", label="по центру")
    d2.bar(xx + 0.2, rate, 0.4, color="#c0392b", label="по касанию (приложение)")
    for i, n in enumerate(cnt):
        d2.text(i, max(rate[i], ratec[i]) + 0.02, f"n={n}", ha="center", fontsize=8.5)
    d2.set_xticks(xx, labels); d2.set_xlabel("от центра пробоины до линии, в радиусах пробоины")
    d2.set_ylabel("доля неверных очков"); d2.legend(fontsize=9); d2.set_ylim(0, max(rate + ratec) * 1.25 + 0.02)
    near_share = err[dv < 1].sum() / max(err.sum(), 1)
    title(d2, 17, "Где ошибается очко (BAT test)", f"{len(hs)} пробоин на фото с найденным яблоком")
    note(d2, RED, f"{near_share:.0%} ошибок — пробоины, касающиеся линии (< 1 радиуса). "
                  "Там решение зависит от долей пикселя: точности эллипса, радиуса пробоины и правила. "
                  "Вдали от линий ошибки — это сбои самой калибровки.", y=-0.15)

    d3 = ax[3][2]
    meth = [("Классика: лес", "Классический: DoH + признаки + лес"),
            ("Классика: бустинг", "Классический: DoH + признаки + бустинг"),
            ("YOLOv8m", "YOLOv8m, порог приложения 0,35")]
    sm = {(s["dataset"], s["method"]): s for s in summary["summary"]}
    for j, (ds, col) in enumerate((("BAT", "#1e88e5"), ("KNSA", "#fb8c00"))):
        vals = [sm[(ds, m)]["F1"] for _, m in meth]
        d3.bar(np.arange(3) + (j - 0.5) * 0.38, vals, 0.38, color=col, label=f"{ds} test")
        for i, v in enumerate(vals):
            d3.text(i + (j - 0.5) * 0.38, v + 0.005, f"{v:.3f}", ha="center", fontsize=8.5)
    d3.set_xticks(range(3), [m for m, _ in meth]); d3.set_ylim(0.7, 1.0); d3.set_ylabel("F1 по пробоинам")
    d3.legend(fontsize=9, loc="upper left")
    title(d3, 18, "Классика против YOLOv8m", "test: BAT 113 фото / 599 пробоин, KNSA 19 фото / 109 пробоин")
    note(d3, RED, "утечка: 11 из 19 фото KNSA test лежат в BAT train, и YOLO и классика их видели. "
                  "На чистых 8 фото (54 пробоины) F1 YOLOv8m 0,916 вместо 0,935; BAT test почти чистый (108 из 113). "
                  "Тесты малы: разница в 1–2 п.п. внутри шума.", y=-0.15)

    d4 = ax[3][3]
    rows = []
    for key, lab in (("mac_mps", "Мак M4 Pro\n(MPS)"), ("ct_cuda", "RTX 5060 Ti\n(CUDA)")):
        b = bench[key]; inf = b["inference"]["native"]
        rows.append((lab, b["calibration"]["median"], inf["pre"], inf["net"], inf["post"]))
    parts = [("калибровка (CPU)", "#c0392b"), ("подготовка", "#90a4ae"), ("сеть", "#1e88e5"), ("постобработка", "#7cb342")]
    for i, row in enumerate(rows):
        left = 0
        for (lab, col), v in zip(parts, row[1:]):
            d4.barh(i, v, left=left, color=col, label=lab if i == 0 else None)
            if v > 3:
                d4.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=9)
            left += v
        d4.text(left + 0.8, i, f"{left:.0f} мс", va="center", fontsize=9.5)
    d4.barh(2, 74, color="#8d6e63", label="классика целиком (CPU)")
    d4.text(75, 2, "74 мс", va="center", fontsize=9.5)
    d4.set_yticks(range(3), [r[0] for r in rows] + ["Классика\n(Мак, CPU)"])
    d4.set_xlabel("мс на фото 640×640 (медиана)"); d4.legend(fontsize=8.5, loc="upper left", ncol=3)
    d4.set_xlim(0, 95); d4.set_ylim(-0.6, 3.4)
    title(d4, 19, "Время по стадиям", "benchmark.py, фото BAT test, 100 прогонов")
    note(d4, RED, "на CUDA калибровка на CPU (36 мс) в 4 раза дольше сети (8,1 мс) — узкое место. "
                  "Калибровка считается заново на каждом кадре, без трекинга мишени между кадрами.", y=-0.15)

    d5 = ax[3][4]; show(d5, img); draw_zones(d5, ell, lw=0.6, alpha=0.7)
    tot = 0
    for x, y, c, r, _ in yb:
        s = get_score_touch_rule(x, y, r, zones); tot += s
        d5.add_patch(Circle((x, y), r, fill=False, ec="#2979ff", lw=1.8))
        d5.text(x + r + 2, y - r - 2, str(s), color="white", fontsize=10, fontweight="bold",
                bbox=dict(fc="#2979ff", ec="none", pad=1.2))
    gt_sum = sum(g[4] for g in gts)
    s_b = sm[("BAT", "YOLOv8m, порог приложения 0,35")]
    title(d5, 20, f"Итог: сумма {tot} (разметка {gt_sum})", "YOLOv8m + эллипс + правило касания")
    note(d5, RED if tot != gt_sum else BLUE,
         f"на BAT test сумма совпадает с разметкой на {s_b['sum_exact']:.0%} фото, средняя ошибка суммы "
         f"{s_b['sum_mae']:.1f} очка (у классики — {sm[('BAT', 'Классический: DoH + признаки + бустинг')]['sum_mae']:.1f}). "
         "Ошибки калибровки и радиуса складываются по всем выстрелам.")

    for r, lab in enumerate(("Калибровка: поиск яблока", "Калибровка: геометрия зон",
                             "Поиск пробоин", "Очки и итог")):
        fig.text(0.012, 0.925 - (r + 0.5) * (0.85 / 4), lab, rotation=90, va="center", ha="center",
                 fontsize=15, fontweight="bold", color="#37474f")
    fig.suptitle("Распознавание результатов стрельбы: конвейер «фото мишени → калибровка зон → пробоины → очки» "
                 "и известные проблемы", fontsize=20, fontweight="bold", x=0.5, y=0.985)
    fig.text(0.5, 0.955, "Пример — фото BAT test 20230517_101641 (GvM, телефон под углом). Цифры на плашках — "
                         "по всему BAT test (113 фото, 599 пробоин) и замерам benchmark.py.   "
                         "Красное — проблема, подтверждённая замером; оранжевое — риск или гипотеза.",
             ha="center", fontsize=12, color="#444")
    fig.text(0.045, 0.012,
             "Вопросы к специалисту:  (1) как надёжно получить гомографию мишени с одного кадра — ключевые точки, "
             "кольца как набор эллипсов, углы листа?   (2) стоит ли заменить калибровку обучаемой моделью "
             "(сегментация колец / регрессия параметров)?   (3) как оценивать радиус пробоины и дуплеты?   "
             "(4) как сделать пограничные уверенности устойчивыми к железу (FP16/MPS против CUDA)?",
             fontsize=12, ha="left", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.6", fc="#f5f5f5", ec="#9e9e9e"))
    fig.savefig(args.out, dpi=args.dpi)
    print("готово:", args.out)
    print(json.dumps({"ring_offsets_zone1": offs[1], "cand_recall": cr, "no_bull": st["no_bull"],
                      "exact_touch": ex_t, "pm1": pm1, "near_share": near_share, "sum": [tot, gt_sum]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
