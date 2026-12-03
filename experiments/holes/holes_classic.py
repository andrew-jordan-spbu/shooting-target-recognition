"""Классический детектор пробоин без нейросетей (базовая линия против YOLO).

1. Калибровка: эллипс чёрного яблока (calibration/black_ellipse.py) задаёт масштаб R и центр.
2. Кадр масштабируется так, что R = R_NORM px — размер пробоины становится почти постоянным.
3. Кандидаты — локальные максимумы детерминанта Гессиана (DoH) на нескольких масштабах:
   DoH реагирует на пятна обеих полярностей (тёмная пробоина на белом, светлая на чёрном)
   и подавляет линии колец и края яблока.
4. Признаки кандидата (инвариантны к масштабу — как признаки, нормированные на радиус ладони,
   в проекте по жестам): отклик и форма пятна, положение относительно колец и осей,
   статистики яркости и цвета в пятне и вокруг него.
5. Случайный лес отделяет пробоины от цифр, линий и мусора; затем подавление дублей.
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shooting_recognition"))
from calibration.black_ellipse import _flat_gray, find_black_ellipse  # noqa: E402

R_NORM = 60.0                       # радиус яблока после масштабирования, px
SIGMAS = (2.5, 3.5, 4.5, 6.0)       # масштабы DoH (пробоина r ≈ 0,095 R ≈ 5,7 px → σ ≈ 4)
RHO_MAX = 4.3                       # дальше от центра пробоин в KNSA нет (зона 1 кончается на 2,61)
RING_PITCH = 8 / 29.75              # шаг колец в радиусах яблока
RING_10 = 5.75 / 29.75
HOLE_R = 0.095                      # типичный радиус пробоины в радиусах яблока

FEATURES = [
    "doh", "log", "sigma", "eig_ratio", "rho", "in_bull", "d_bull_edge", "ring_frac",
    "axis", "mean_in", "std_in", "min_in", "max_in", "mean_ring", "contrast", "abs_contrast",
    "sat_in", "val_in", "hue_sin", "hue_cos", "edge_in", "radial_coh", "rank_doh",
    "dark_ctx", "edge_ctx",
]
PATCH = 11                          # сторона нормированного фрагмента вокруг кандидата


def vector(c):
    """Вектор признаков кандидата: именованные признаки + фрагмент PATCH×PATCH."""
    return np.concatenate([[c["f"][n] for n in FEATURES], c["patch"]])


def _hessian(img, s):
    g = cv2.GaussianBlur(img, (0, 0), s)
    hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    return hxx * s * s, hyy * s * s, hxy * s * s


def _rect(x, y, ell):
    """Координаты в «выпрямленной» мишени (единица — радиус яблока)."""
    (cx, cy), (d1, d2), ang = ell
    t = math.radians(ang)
    dx, dy = x - cx, y - cy
    u = (dx * math.cos(t) + dy * math.sin(t)) / (d1 / 2)
    v = (-dx * math.sin(t) + dy * math.cos(t)) / (d2 / 2)
    return u, v


def prepare(frame):
    """Калибровка и нормировка масштаба. Возвращает dict или None (яблоко не найдено)."""
    found = find_black_ellipse(frame)
    if found is None:
        return None
    ell = found[0]
    R = math.sqrt(ell[1][0] * ell[1][1]) / 2
    k = R_NORM / R
    img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    (cx, cy), (d1, d2), ang = ell
    ell_s = ((cx * k, cy * k), (d1 * k, d2 * k), ang)
    return {"img": img, "k": k, "ell": ell, "ell_s": ell_s, "R": R}


def candidates(prep, doh_min=0.6, max_cands=400):
    """Кандидаты (x, y, sigma) и признаки в координатах масштабированного кадра."""
    img, ell = prep["img"], prep["ell_s"]
    h, w = img.shape[:2]
    flat = _flat_gray(img).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    edges = cv2.Canny(cv2.GaussianBlur(flat.astype(np.uint8), (3, 3), 0), 40, 120)
    gx = cv2.Sobel(cv2.GaussianBlur(flat, (0, 0), 1.5), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(flat, (0, 0), 1.5), cv2.CV_32F, 0, 1)

    best_doh = np.full((h, w), -np.inf, np.float32)
    best_s = np.zeros((h, w), np.float32)
    best_log = np.zeros((h, w), np.float32)
    best_ratio = np.zeros((h, w), np.float32)
    for s in SIGMAS:
        hxx, hyy, hxy = _hessian(flat, s)
        det = (hxx * hyy - hxy * hxy) / 100.0
        tr = hxx + hyy
        disc = np.sqrt(np.maximum(((hxx - hyy) / 2) ** 2 + hxy ** 2, 0))
        l1, l2 = np.abs(tr / 2 + disc), np.abs(tr / 2 - disc)
        ratio = np.minimum(l1, l2) / (np.maximum(l1, l2) + 1e-6)
        upd = det > best_doh
        best_doh[upd], best_s[upd], best_log[upd], best_ratio[upd] = det[upd], s, tr[upd], ratio[upd]

    # ROI: не дальше RHO_MAX от центра и не у края кадра
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = _rect(xx, yy, ell)
    rho_map = np.hypot(u, v)
    roi = (rho_map < RHO_MAX)
    roi[:4, :] = roi[-4:, :] = False
    roi[:, :4] = roi[:, -4:] = False
    peak = (best_doh == cv2.dilate(best_doh, np.ones((7, 7), np.uint8))) & (best_doh > doh_min) & roi
    ys, xs = np.nonzero(peak)
    order = np.argsort(-best_doh[ys, xs])[:max_cands]
    ys, xs = ys[order], xs[order]

    out = []
    for rank, (y, x) in enumerate(zip(ys, xs)):
        s = float(best_s[y, x])
        r = max(2.0, s * math.sqrt(2))
        rin, rout = int(math.ceil(r)), int(math.ceil(2 * r))
        y0, y1, x0, x1 = max(0, y - rout), min(h, y + rout + 1), max(0, x - rout), min(w, x + rout + 1)
        py, px = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(px - x, py - y)
        m_in, m_ring = d <= r, (d > r) & (d <= 2 * r)
        patch = flat[y0:y1, x0:x1]
        pin, pring = patch[m_in], patch[m_ring]
        hs = hsv[y0:y1, x0:x1][m_in]
        hue = hs[:, 0] * (2 * math.pi / 180)
        # радиальная согласованность градиента: у круглой пробоины градиент направлен к центру/от центра
        ex, ey = (px - x)[m_ring], (py - y)[m_ring]
        nn = np.hypot(ex, ey) + 1e-6
        g_x, g_y = gx[y0:y1, x0:x1][m_ring], gy[y0:y1, x0:x1][m_ring]
        gn = np.hypot(g_x, g_y) + 1e-6
        coh = float(np.sum(np.abs(g_x * ex + g_y * ey) / nn) / np.sum(gn))
        uu, vv = _rect(x, y, ell)
        rho = math.hypot(uu, vv)
        phi = math.atan2(vv, uu)
        feats = {
            "doh": float(best_doh[y, x]), "log": float(best_log[y, x]), "sigma": s,
            "eig_ratio": float(best_ratio[y, x]), "rho": rho, "in_bull": float(rho < 1),
            "d_bull_edge": abs(rho - 1),
            "ring_frac": abs(((rho - RING_10) / RING_PITCH) % 1 - 0.5),
            "axis": min(abs(math.sin(phi)), abs(math.cos(phi))),
            "mean_in": float(pin.mean()), "std_in": float(pin.std()), "min_in": float(pin.min()),
            "max_in": float(pin.max()), "mean_ring": float(pring.mean()) if pring.size else 0.0,
            "contrast": float(pin.mean() - (pring.mean() if pring.size else 0)),
            "abs_contrast": abs(float(pin.mean() - (pring.mean() if pring.size else 0))),
            "sat_in": float(hs[:, 1].mean()), "val_in": float(hs[:, 2].mean()),
            "hue_sin": float(np.mean(np.sin(hue))), "hue_cos": float(np.mean(np.cos(hue))),
            "edge_in": float(np.mean(edges[y0:y1, x0:x1][m_in] > 0)),
            "radial_coh": coh, "rank_doh": rank / max(len(ys), 1),
        }
        # контекст: доля тёмного и границ в кольце 2r–5r (логотип, таблица, текст — тёмное вокруг)
        R5 = int(math.ceil(5 * r))
        cy0, cy1, cx0, cx1 = max(0, y - R5), min(h, y + R5 + 1), max(0, x - R5), min(w, x + R5 + 1)
        qy, qx = np.mgrid[cy0:cy1, cx0:cx1]
        dq = np.hypot(qx - x, qy - y)
        m_ctx = (dq > 2 * r) & (dq <= 5 * r)
        feats["dark_ctx"] = float(np.mean(flat[cy0:cy1, cx0:cx1][m_ctx] < 70))
        feats["edge_ctx"] = float(np.mean(edges[cy0:cy1, cx0:cx1][m_ctx] > 0))
        # нормированный фрагмент 4r×4r → PATCH×PATCH (z-нормировка яркости)
        half = 2 * r
        M = np.float32([[PATCH / (2 * half), 0, PATCH / 2 - x * PATCH / (2 * half)],
                        [0, PATCH / (2 * half), PATCH / 2 - y * PATCH / (2 * half)]])
        pt = cv2.warpAffine(flat, M, (PATCH, PATCH), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        pt = (pt - pt.mean()) / (pt.std() + 1e-3)
        out.append({"x": float(x), "y": float(y), "r": r, "f": feats, "patch": pt.ravel()})
    return out


def nms(dets, min_dist):
    """dets: [(x, y, score, ...)], оставляет лучший в радиусе min_dist."""
    keep = []
    for d in sorted(dets, key=lambda t: -t[2]):
        if all(math.hypot(d[0] - k[0], d[1] - k[1]) >= min_dist for k in keep):
            keep.append(d)
    return keep


def detect(frame, clf, thr):
    """Пробоины в координатах исходного кадра: [(x, y, prob, r)]."""
    prep = prepare(frame)
    if prep is None:
        return [], None
    cands = candidates(prep)
    if not cands:
        return [], prep
    X = np.array([vector(c) for c in cands])
    p = clf.predict_proba(X)[:, 1]
    k = prep["k"]
    dets = [(c["x"] / k, c["y"] / k, float(pi), c["r"] / k) for c, pi in zip(cands, p) if pi >= thr]
    return nms(dets, HOLE_R * prep["R"] * 1.5), prep
