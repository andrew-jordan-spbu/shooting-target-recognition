"""Classical microaneurysm detectors (no neural networks).

Both work on the photo scaled so that the FOV radius is R_NORM (see ma_data.py).

1. cht   — baseline of the reference paper (Biomedicines 14(2):359): gray = 0.5R + 0.5G,
           median filter, difference "median − gray" (dark spots become bright), CLAHE,
           circular Hough transform with small radii.
2. blobs — the detector moved over from the bullet holes: candidates are local maxima of the
           determinant of Hessian (DoH) on several scales, dark blobs only; scale-invariant
           features (normalised by the FOV radius) + 9×9 patch; gradient boosting separates
           MAs from vessel crossings, haemorrhage edges and noise.
"""
import math

import cv2
import numpy as np

from ma_data import R_NORM, find_fov

SIGMAS = (1.5, 2.2, 3.2, 4.5)       # MA diameter after scaling ≈ 4–13 px (IDRiD median 12)
PATCH = 9
MAX_CANDS = 5000
RANK_EPS = 16.0                     # DoH is ranked relative to local contrast: doh / (bg_std² + eps)

FEATURES = [
    "doh", "log", "sigma", "eig_ratio", "rho", "g_in", "g_ring", "contrast", "contrast_n",
    "r_in", "rg_ratio", "bg_med", "bg_std", "ves_ctx", "dark_ctx", "doh_rank",
    "tophat", "diff_med",
]


def normalise(img, fov=None):
    """Scale to R = R_NORM and crop to the FOV box. Returns (img_n, mask_n, k, (ox, oy))."""
    cx, cy, R = fov if fov else find_fov(img)
    k = R_NORM / R
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    h, w = im.shape[:2]
    x0, y0 = max(0, int(cx * k - R_NORM)), max(0, int(cy * k - R_NORM))
    x1, y1 = min(w, int(cx * k + R_NORM)), min(h, int(cy * k + R_NORM))
    im = im[y0:y1, x0:x1]
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    mask = (np.hypot(xx + x0 - cx * k, yy + y0 - cy * k) < 0.96 * R_NORM) & (im[:, :, 2] > 10)
    return im, mask, k, (x0, y0)


def _gray(im):
    return (0.5 * im[:, :, 2].astype(np.float32) + 0.5 * im[:, :, 1].astype(np.float32))


def _hessian(img, s):
    g = cv2.GaussianBlur(img, (0, 0), s)
    hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) * s * s
    hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) * s * s
    hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) * s * s
    return hxx, hyy, hxy


def preprocess_paper(im, mask):
    """3-channel input after the reference paper: [0.5R+0.5G, CLAHE(median − gray), CLAHE(green)].
    Used instead of RGB for the "preprocessed input" YOLO variant."""
    gray = _gray(im)
    gray[~mask] = float(np.median(gray[mask]))
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    diff = np.clip(cv2.medianBlur(g8, 25).astype(np.float32) - gray, 0, None)
    diff = np.clip(diff * 4, 0, 255).astype(np.uint8)          # fixed gain: same scale on every photo
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green = im[:, :, 1].copy()
    green[~mask] = int(np.median(green[mask]))
    out = cv2.merge([g8, clahe.apply(diff), clahe.apply(green)])
    out[~mask] = 0
    return out


RING = (6, 15)            # px: annulus used to fit the polynomial background


def ring_poly_kernel(r_in=RING[0], r_out=RING[1]):
    """Linear kernel: value of the quadratic fitted on the ring, evaluated at the centre.
    A smooth (up to quadratic) background gives residual 0 — "grey everywhere, spike on the MA"."""
    yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1].astype(np.float64)
    d = np.hypot(xx, yy)
    m = (d >= r_in) & (d <= r_out)
    A = np.stack([np.ones(m.sum()), xx[m], yy[m], xx[m] ** 2, xx[m] * yy[m], yy[m] ** 2], 1)
    w = np.linalg.pinv(A)[0]              # row giving the constant term = fit at (0, 0)
    k = np.zeros_like(xx)
    k[m] = w
    return k.astype(np.float32)


def preprocess_expert(im, mask):
    """3-channel input after the CV expert's advice: [green, polynomial residual of the inverted green
    (smooth background → grey 64, dark blob → spike), Cr of YCrCb]."""
    g = im[:, :, 1].astype(np.float32)
    g[~mask] = float(np.median(g[mask]))
    inv = 255.0 - g
    res = inv - cv2.filter2D(inv, -1, ring_poly_kernel(), borderType=cv2.BORDER_REFLECT)
    res8 = np.clip(64 + 6 * res, 0, 255).astype(np.uint8)          # fixed gain: same scale on every photo
    cr = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    out = cv2.merge([np.clip(g, 0, 255).astype(np.uint8), res8, cr])
    out[~mask] = 0
    return out


# ── 1. circular Hough baseline ──────────────────────────────────────────

def cht_map(im, mask):
    gray = _gray(im)
    gray[~mask] = float(np.median(gray[mask]))
    med = cv2.medianBlur(gray.astype(np.uint8), 25).astype(np.float32)
    diff = np.clip(med - gray, 0, None)
    diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(diff)


def detect_cht(im, mask, param2=10.0, param1=80.0, rmin=3, rmax=11, blur=1.0):
    """[(x, y, score, r)] in normalised coords. Score = mean of the enhanced map inside the circle."""
    enh = cht_map(im, mask)
    src = cv2.GaussianBlur(enh, (0, 0), blur) if blur else enh
    c = cv2.HoughCircles(src, cv2.HOUGH_GRADIENT, dp=1, minDist=5, param1=param1, param2=param2,
                         minRadius=rmin, maxRadius=rmax)
    out = []
    if c is not None:
        for x, y, r in c[0]:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < mask.shape[0] and 0 <= xi < mask.shape[1] and mask[yi, xi]:
                y0, y1 = max(0, yi - int(r)), yi + int(r) + 1
                x0, x1 = max(0, xi - int(r)), xi + int(r) + 1
                out.append((float(x), float(y), float(enh[y0:y1, x0:x1].mean()) / 255.0, float(r)))
    return out


# ── 2. DoH blobs + boosting ─────────────────────────────────────────────

def candidates(im, mask):
    """Candidates and their feature matrix, vectorised. Returns (xy[N,2], sigma[N], X[N,F])."""
    g = im[:, :, 1].astype(np.float32)
    r = im[:, :, 2].astype(np.float32)
    gray = _gray(im)
    fill = float(np.median(gray[mask]))
    gray[~mask] = fill
    g = np.where(mask, g, float(np.median(g[mask])))
    h, w = gray.shape

    best = np.full((h, w), -np.inf, np.float32)
    bs = np.zeros((h, w), np.float32)
    blog = np.zeros((h, w), np.float32)
    bratio = np.zeros((h, w), np.float32)
    ves = np.zeros((h, w), np.float32)                 # line-likeness (vessels) over scales
    for s in SIGMAS:
        hxx, hyy, hxy = _hessian(gray, s)
        det = (hxx * hyy - hxy * hxy)
        tr = hxx + hyy
        disc = np.sqrt(np.maximum(((hxx - hyy) / 2) ** 2 + hxy ** 2, 0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc            # l1 ≥ l2
        ratio = np.abs(l2) / (np.abs(l1) + 1e-6)
        dark = (l2 > 0)                                   # both eigenvalues > 0 → dark blob
        det = np.where(dark, det, -np.inf)
        upd = det > best
        best[upd], bs[upd], blog[upd], bratio[upd] = det[upd], s, tr[upd], ratio[upd]
        ves = np.maximum(ves, np.where(l1 > 0, l1 - np.maximum(l2, 0), 0))

    med = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), 25).astype(np.float32)
    diff_med = med - gray
    tophat = cv2.morphologyEx(np.clip(255 - gray, 0, 255).astype(np.uint8), cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(np.float32)
    bg = cv2.blur(gray, (31, 31))
    bg2 = cv2.blur(gray * gray, (31, 31))
    bg_std = np.sqrt(np.maximum(bg2 - bg * bg, 0))
    g_in = cv2.blur(g, (3, 3))
    r_in = cv2.blur(r, (3, 3))
    ring_k = np.zeros((9, 9), np.float32)
    yy, xx = np.mgrid[-4:5, -4:5]
    ring_k[(np.hypot(xx, yy) > 2.5) & (np.hypot(xx, yy) <= 4.5)] = 1
    ring_k /= ring_k.sum()
    g_ring = cv2.filter2D(g, -1, ring_k)
    ves_ctx = cv2.blur(ves, (15, 15))
    dark_ctx = cv2.blur((diff_med > 12).astype(np.float32), (21, 21))

    valid = mask.copy()
    valid[:PATCH, :] = valid[-PATCH:, :] = False
    valid[:, :PATCH] = valid[:, -PATCH:] = False
    pos = best[np.isfinite(best)]
    thr = max(1e-3, float(np.percentile(pos, 50))) if pos.size else 1e-3
    peak = (best == cv2.dilate(best, np.ones((5, 5), np.uint8))) & (best > thr) & valid
    ys, xs = np.nonzero(peak)
    order = np.argsort(-(best[ys, xs] / (bg_std[ys, xs] ** 2 + RANK_EPS)))[:MAX_CANDS]
    ys, xs = ys[order], xs[order]
    n = len(ys)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros((0, len(FEATURES) + PATCH * PATCH))

    cy, cx = h / 2, w / 2   # FOV centre ≈ crop centre
    f = {
        "doh": best[ys, xs], "log": blog[ys, xs], "sigma": bs[ys, xs], "eig_ratio": bratio[ys, xs],
        "rho": np.hypot(xs - cx, ys - cy) / R_NORM, "g_in": g_in[ys, xs], "g_ring": g_ring[ys, xs],
        "contrast": g_ring[ys, xs] - g_in[ys, xs],
        "contrast_n": (g_ring[ys, xs] - g_in[ys, xs]) / (bg_std[ys, xs] + 1),
        "r_in": r_in[ys, xs], "rg_ratio": r_in[ys, xs] / (g_in[ys, xs] + 1), "bg_med": bg[ys, xs],
        "bg_std": bg_std[ys, xs], "ves_ctx": ves_ctx[ys, xs], "dark_ctx": dark_ctx[ys, xs],
        "doh_rank": np.arange(n) / n, "tophat": tophat[ys, xs], "diff_med": diff_med[ys, xs],
    }
    F = np.stack([f[k] for k in FEATURES], 1).astype(np.float32)
    hp = PATCH // 2
    offs_y, offs_x = np.mgrid[-hp:hp + 1, -hp:hp + 1]
    P = g[ys[:, None, None] + offs_y, xs[:, None, None] + offs_x].reshape(n, -1)
    P = (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-3)
    return np.stack([xs, ys], 1).astype(np.float32), bs[ys, xs], np.hstack([F, P])


def nms(dets, min_dist=4.0):
    keep = []
    for d in sorted(dets, key=lambda t: -t[2]):
        if all(math.hypot(d[0] - q[0], d[1] - q[1]) >= min_dist for q in keep):
            keep.append(d)
    return keep
