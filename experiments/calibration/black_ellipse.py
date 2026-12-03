"""Поиск чёрного яблока мишени и нормированный радиус точки относительно него.

Приёмы из проекта по сегментации кисти (~/hand-segmentation): выравнивание освещения,
порог Оцу, морфология эллиптическим ядром, отбор связных областей по форме.
Плюс робастная подгонка эллипса и проверка кандидата по концентрическим кольцам вокруг.
"""
import math

import cv2
import numpy as np

_SUPPORT_RHO = np.linspace(1.08, 2.7, 41)   # где искать кольца снаружи яблока (в радиусах яблока)
_SUPPORT_ANGLES = np.linspace(0, 2 * math.pi, 96, endpoint=False)


def _flat_gray(frame):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # выравнивание освещения: делим на сильно размытый фон (тени, виньетирование)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.08 * max(h, w))
    return np.clip(gray / (bg + 1e-3) * 128, 0, 255).astype(np.uint8)


def _robust_fit(points):
    """fitEllipse с отбрасыванием выбросов (пробоины и цифры на краю яблока)."""
    pts = points.reshape(-1, 2).astype(np.float32)
    ell = cv2.fitEllipse(pts)
    for _ in range(3):
        r = np.array([norm_radius(x, y, ell) for x, y in pts])
        keep = np.abs(r - 1) < max(0.04, 2.5 * np.median(np.abs(r - 1)))
        if keep.sum() < 20 or keep.all():
            break
        pts = pts[keep]
        ell = cv2.fitEllipse(pts)
    return ell


def _ellipse_points(ell, k, angles=_SUPPORT_ANGLES):
    (cx, cy), (d1, d2), ang = ell
    a, b, t = d1 / 2 * k, d2 / 2 * k, math.radians(ang)
    ca, sa = math.cos(t), math.sin(t)
    x = cx + a * np.cos(angles) * ca - b * np.sin(angles) * sa
    y = cy + a * np.cos(angles) * sa + b * np.sin(angles) * ca
    return x, y


def concentric_support(edges, ell):
    """Доля углов, где на подобных эллипсах снаружи кандидата есть граница (кольца мишени).
    Среднее по 8 самым «кольцевым» радиусам: у яблока высоко, у логотипа и таблиц — низко."""
    h, w = edges.shape
    dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    vals = []
    for k in _SUPPORT_RHO:
        x, y = _ellipse_points(ell, k)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if inside.mean() < 0.5:
            vals.append(0.0)
            continue
        xi, yi = x[inside].astype(int), y[inside].astype(int)
        vals.append(float(np.mean(dil[yi, xi] > 0)) * inside.mean())
    return float(np.mean(sorted(vals)[-8:]))


def find_black_ellipse(frame, debug=None):
    """Эллипс чёрного яблока ((cx, cy), (d1, d2), angle) в координатах кадра или None."""
    h, w = frame.shape[:2]
    flat = _flat_gray(frame)
    _, dark = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(0.012 * min(h, w)) | 1)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges = cv2.Canny(cv2.GaussianBlur(flat, (3, 3), 0), 40, 120)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cands = []
    for c in contours:
        area = cv2.contourArea(c)   # внешний контур: белые кольца и пробоины внутри уже «залиты»
        if area < 0.004 * h * w or len(c) < 20:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # касается края кадра — фон, стол, тень
        hull = cv2.convexHull(c)
        solidity = area / max(cv2.contourArea(hull), 1)
        ell = _robust_fit(c)
        (_, _), (d1, d2), _ = ell
        if min(d1, d2) < 5 or min(d1, d2) / max(d1, d2) < 0.3:
            continue
        mask_e = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask_e, ell, 255, -1)
        mask_c = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask_c, [c], -1, 255, -1)
        iou = np.count_nonzero(mask_e & mask_c) / max(np.count_nonzero(mask_e | mask_c), 1)
        cands.append({"ell": ell, "shape": iou * solidity, "area": area})
    if not cands:
        return None
    cands.sort(key=lambda d: -d["shape"] * math.sqrt(d["area"]))
    for d in cands[:6]:
        d["support"] = concentric_support(edges, d["ell"])
        d["score"] = d["shape"] * math.sqrt(d["area"]) * (0.05 + d["support"])
    best = max(cands[:6], key=lambda d: d["score"])
    if debug is not None:
        debug.update(dark=dark, edges=edges, cands=cands[:6])
    return best["ell"]


def norm_radius(x, y, ell):
    """Радиус точки в «радиусах яблока»: 1 — край яблока (аффинное выпрямление эллипса в круг)."""
    (cx, cy), (d1, d2), ang = ell
    a, b = d1 / 2, d2 / 2
    t = math.radians(ang)
    dx, dy = x - cx, y - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    return math.hypot(u / a, v / b)
