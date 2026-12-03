"""
Target calibration via the black aiming mark ("bull").

The bull is found as a dark, convex, ellipse-shaped blob; the scoring zones
are then laid out as concentric similar ellipses using a fixed template
(ISSF 10 m air pistol by default). Works under moderate perspective because a
circle seen at an angle is (approximately) an ellipse.

Techniques borrowed from the hand-segmentation project: illumination
flattening, Otsu threshold, elliptical morphology, connected-component
selection by shape. Candidates are additionally ranked by how many concentric
ring edges surround them, which rejects logos and text blocks.

Targets of other layouts (bull = zones 9-10, wider rings, only zones 6-10, ...)
are handled by reading the ring lines themselves: brightness is sampled along
rays in bull-normalised coordinates (where the ring ellipses become circles),
the ring-line response |I - smooth(I)| is taken in either polarity, and the
median over rays gives a radial profile. The ring step and the number of zones
inside the bull are fitted to that profile and every ring is snapped to its
printed line. The ISSF template is kept unless the fitted layout explains the
lines clearly better.

Evaluated on the KNSA dataset (176 images, 958 labelled holes):
exact score 81 % (touch rule), within ±1 100 %, ~7 ms per image.
See experiments/calibration/.
"""

import math
from typing import Optional, Tuple

import cv2
import numpy as np

Ellipse = Tuple[Tuple[float, float], Tuple[float, float], float]

# Outer radius of zone n in units of the bull radius.
# ISSF 10 m air pistol: r(n) = 5.75 + 8 * (10 - n) mm, bull = zones 7-10 (29.75 mm).
TEMPLATES = {
    "issf_air_pistol": {n: (5.75 + 8 * (10 - n)) / 29.75 for n in range(10, 0, -1)},
}
DEFAULT_TEMPLATE = "issf_air_pistol"
FITTED_TEMPLATE = "fitted"  # ring layout read from the printed lines (see fit_rings)
ISSF_STEP = 8 / 29.75  # ISSF air pistol ring step in bull radii

_MIN_SHAPE = 0.85  # IoU(contour, fitted ellipse) * solidity required to trust the bull
_MIN_AREA = 0.004  # bull area as a fraction of the frame
_MIN_AXIS_RATIO = 0.3  # minor/major axis: lower = steeper viewing angle
_SUPPORT_RHO = np.linspace(1.08, 2.7, 41)
_SUPPORT_ANGLES = np.linspace(0, 2 * math.pi, 96, endpoint=False)


def _flat_gray(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.08 * max(h, w))
    return np.clip(gray / (bg + 1e-3) * 128, 0, 255).astype(np.uint8)


def norm_radius(x: float, y: float, ell: Ellipse) -> float:
    """Distance of (x, y) from the bull centre in bull radii (1.0 = bull edge)."""
    (cx, cy), (d1, d2), ang = ell
    t = math.radians(ang)
    dx, dy = x - cx, y - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    return math.hypot(u / (d1 / 2), v / (d2 / 2))


def _robust_fit(points: np.ndarray) -> Ellipse:
    """fitEllipse with outlier rejection (holes and digits on the bull edge)."""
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


def _ellipse_points(ell: Ellipse, k: float):
    (cx, cy), (d1, d2), ang = ell
    a, b, t = d1 / 2 * k, d2 / 2 * k, math.radians(ang)
    ca, sa = math.cos(t), math.sin(t)
    c, s = np.cos(_SUPPORT_ANGLES), np.sin(_SUPPORT_ANGLES)
    return cx + a * c * ca - b * s * sa, cy + a * c * sa + b * s * ca


def _concentric_support(edges: np.ndarray, ell: Ellipse) -> float:
    """Mean edge coverage on the 8 most ring-like similar ellipses outside the candidate."""
    h, w = edges.shape
    dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    vals = []
    for k in _SUPPORT_RHO:
        x, y = _ellipse_points(ell, k)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if inside.mean() < 0.5:
            vals.append(0.0)
            continue
        vals.append(float(np.mean(dil[y[inside].astype(int), x[inside].astype(int)] > 0))
                    * inside.mean())
    return float(np.mean(sorted(vals)[-8:]))


def _candidate(c: np.ndarray, h: int, w: int) -> Optional[dict]:
    """Shape score of one dark external contour as a bull candidate, or None."""
    area = cv2.contourArea(c)  # external contour: white rings/holes inside are filled
    if area < _MIN_AREA * h * w or len(c) < 20:
        return None
    x, y, bw, bh = cv2.boundingRect(c)
    if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
        return None  # touches the frame border: background, table, shadow
    solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
    ell = _robust_fit(c)
    d1, d2 = ell[1]
    if min(d1, d2) < 5 or min(d1, d2) / max(d1, d2) < _MIN_AXIS_RATIO:
        return None
    mask_e = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask_e, ell, 255, -1)
    mask_c = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask_c, [c], -1, 255, -1)
    iou = np.count_nonzero(mask_e & mask_c) / max(np.count_nonzero(mask_e | mask_c), 1)
    return {"ell": ell, "shape": iou * solidity, "area": area}


def find_black_ellipse(frame: np.ndarray) -> Optional[Tuple[Ellipse, float]]:
    """Return (ellipse, shape_quality) of the bull in frame coordinates, or None."""
    h, w = frame.shape[:2]
    flat = _flat_gray(frame)
    _, dark = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(0.012 * min(h, w)) | 1)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    edges = cv2.Canny(cv2.GaussianBlur(flat, (3, 3), 0), 40, 120)
    # Two masks: a light opening keeps the bull outline intact; a strong opening (kernel wider
    # than ring lines and digits) cuts the bull loose when lines/holes bridge it to the rings,
    # the logo or a dark background (e.g. a wooden floor).
    k2 = max(7, int(0.025 * min(h, w)) | 1)
    masks = [cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
             for ko in (5, k2)]

    cands = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            cand = _candidate(c, h, w)
            if cand is not None:
                cands.append(cand)
    if not cands:
        return None

    cands.sort(key=lambda d: -d["shape"] * math.sqrt(d["area"]))
    top = cands[:10]  # both masks may contribute a copy of the same bull
    for d in top:
        d["score"] = d["shape"] * math.sqrt(d["area"]) * (0.05 + _concentric_support(edges, d["ell"]))
    best = max(top, key=lambda d: d["score"])
    return best["ell"], best["shape"]


# ── Ring-line fit ─────────────────────────────────────────────────────────

_RING_RAYS = 120
_RING_STEP_PX = 0.75   # radial sampling step
_RING_TOL = 0.04       # radial tolerance as a fraction of the radius (paper warp, ellipse error)
_RING_MIN_COV = 0.4    # share of rays inside the frame needed to use a radius
_ALT_GAIN = 1.25       # a non-ISSF layout must explain the ring lines this much better
_ALT_MIN_CONTRAST = 6.0
_ALT_MIN_STEP_DIFF = 0.08
_RING_COUNT_POW = 0.6  # reward for each additional ring explained
_ALT_MIN_RINGS = 3     # rings outside the bull needed to trust a non-ISSF layout
_ALT_MIN_SEPARATION = 2.2  # weakest fitted line / strongest gap between lines
_ISSF_LIKE_STEP = 0.25    # relative step difference still treated as an ISSF-like target
_ALT_MIN_AXIS_RATIO = 0.8  # bull minor/major axis: under steeper views the rings are not
                           # similar ellipses any more and the ISSF template is kept


def _ring_response(flat: np.ndarray, ell: Ellipse):
    """
    Median over rays of the ring-line response against the normalised radius.
    Returns (tolerant, fine, drho): `tolerant` takes the max within ±_RING_TOL·rho
    along each ray before the median (wavy rings on warped paper), `fine` does not.
    rho = (i + 1) * drho; NaN where too few rays are inside the frame.
    """
    (cx, cy), (d1, d2), ang = ell
    a, b = d1 / 2, d2 / 2
    r_px = max(min(a, b), 1.0)
    t = math.radians(ang)
    h, w = flat.shape
    drho = _RING_STEP_PX / r_px
    rho = np.arange(1, int(math.hypot(h, w) / _RING_STEP_PX) + 1) * drho
    th = np.linspace(0, 2 * math.pi, _RING_RAYS, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    X = cx + np.outer(rho, a * c * math.cos(t) - b * s * math.sin(t))
    Y = cy + np.outer(rho, a * c * math.sin(t) + b * s * math.cos(t))
    ok = (X >= 1) & (X < w - 2) & (Y >= 1) & (Y < h - 2)
    rows = np.flatnonzero(ok.mean(axis=1) >= _RING_MIN_COV)
    n = int(rows[-1]) + 1 if len(rows) else 0
    if n < 10:
        return None
    ok = ok[:n]
    V = cv2.remap(flat.astype(np.float32), X[:n].astype(np.float32), Y[:n].astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sigma = 5.0 / _RING_STEP_PX
    k = int(6 * sigma) | 1
    R = np.abs(V - cv2.GaussianBlur(V, (1, k), sigmaX=0, sigmaY=sigma))
    R[~ok] = -1.0
    cnt = ok.sum(axis=1)
    idx = np.maximum(cnt - 1, 0) // 2

    def median_rows(M):
        M = np.where(ok, M, np.inf)
        M.sort(axis=1)
        out = M[np.arange(n), idx]
        out[cnt == 0] = np.nan
        return out

    tol = 2 * np.maximum(1.5, _RING_TOL * rho[:n] * r_px) / _RING_STEP_PX + 1
    widths = np.unique(np.geomspace(3, max(3.0, tol.max()), 6).astype(int) | 1)
    pick = np.abs(tol[:, None] - widths[None, :]).argmin(axis=1)
    tolerant = np.full(n, np.nan)
    fine = None
    for i, wd in enumerate(widths):
        med = median_rows(cv2.dilate(R, np.ones((int(wd), 1), np.uint8)))
        if i == 0:
            fine = med
        tolerant[pick == i] = med[pick == i]
    tolerant[cnt < _RING_MIN_COV * _RING_RAYS] = np.nan
    fine[cnt < _RING_MIN_COV * _RING_RAYS] = np.nan
    return tolerant, fine, drho


def _sample(prof: np.ndarray, drho: float, x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    i = np.rint(x / drho).astype(int) - 1
    out = np.full(x.shape, np.nan)
    m = (i >= 0) & (i < len(prof))
    out[m] = prof[i[m]]
    return out


def _fit_outer(prof: np.ndarray, drho: float):
    """
    Rings outside the bull: lines at first + j*step, j = 0..J-1. Score = mean response on
    the lines minus mean response half-way between them (a doubled step puts real lines on
    the midpoints, a halved one puts blanks on the lines), weighted by J**_RING_COUNT_POW so
    that explaining more rings pays off but blank paper past the last ring does not.
    Returns (score, step, first, J, truncated) or None.
    """
    steps = np.geomspace(0.12, 2.0, 200)[:, None, None]
    first = 1 + np.linspace(0.7, 1.3, 7)[None, :, None] * steps
    j = np.arange(9)[None, None, :]
    lines = first + j * steps
    mids = np.where(j == 0, (1 + first) / 2, lines - steps / 2)
    L, M = _sample(prof, drho, lines), _sample(prof, drho, mids)
    valid = ~np.isnan(L) & ~np.isnan(M)
    prefix = np.cumprod(valid, axis=2).astype(bool)
    J = np.arange(1, 10)
    C = (np.cumsum(np.where(valid, L, 0), axis=2) - np.cumsum(np.where(valid, M, 0), axis=2)) / J
    C = C * J ** _RING_COUNT_POW
    C[~prefix] = -np.inf
    C[..., 0] = -np.inf  # at least two rings
    if not np.isfinite(C).any():
        return None
    jbest = C.argmax(axis=2)
    cbest = C.max(axis=2)
    si, oi = np.unravel_index(np.argmax(cbest), cbest.shape)
    step, f0, nj = float(steps[si, 0, 0]), float(first[si, oi, 0]), int(jbest[si, oi]) + 1
    truncated = nj < 9 and bool(np.isnan(_sample(prof, drho, f0 + nj * step)))
    return float(cbest[si, oi]), step, f0, nj, truncated


def _fit_inner(prof: np.ndarray, drho: float, step_out: float):
    """
    Ring lines inside the bull (white on black): m lines at 1 - j*step, the innermost one
    being the 10-ring. The largest m whose every line stands out is taken.
    Returns (m, step) — m = 0 when the bull is the 10-ring itself.
    """
    for m in (3, 2, 1):
        best = None
        for step in np.linspace(0.75, 1.33, 30) * step_out:
            if 1 - m * step < 0.04:
                break
            lines = 1 - step * np.arange(1, m + 1)
            L, M = _sample(prof, drho, lines), _sample(prof, drho, lines + step / 2)
            if np.isnan(L).any() or np.isnan(M).any():
                continue
            # among layouts whose lines all stand out, the step closest to the outer one
            # (an inner-ten circle must not pass for the 10-ring)
            dev = abs(math.log(step / step_out))
            if L.min() >= 2.5 * M.mean() + 2 and (best is None or dev < best[0]):
                best = (dev, float(step))
        if best:
            return m, best[1]
    return 0, None


def _snap(fine: np.ndarray, drho: float, r: float, window: float) -> float:
    """Move a ring radius to the strongest line response within ±window."""
    lo, hi = max(0, int((r - window) / drho) - 1), min(len(fine), int((r + window) / drho))
    seg = fine[lo:hi]
    if hi - lo < 3 or np.all(np.isnan(seg)):
        return r
    return (lo + int(np.nanargmax(seg)) + 1) * drho


def fit_rings(frame: np.ndarray, ell: Ellipse) -> Optional[dict]:
    """
    Zone radii {score: radius in bull radii} read from the printed ring lines, or None to keep
    the ISSF air pistol template: the fitted layout is used only when a near-frontal shot shows
    at least _ALT_MIN_RINGS clearly separated rings that the template does not explain.
    """
    d1, d2 = ell[1]
    if min(d1, d2) / max(d1, d2) < _ALT_MIN_AXIS_RATIO:
        return None
    resp = _ring_response(_flat_gray(frame), ell)
    if resp is None:
        return None
    prof, fine, drho = resp
    outer = _fit_outer(prof, drho)
    if outer is None:
        return None
    contrast, step, first, nj, truncated = outer

    # Every fitted line must stand out against every gap: on small or steeply tilted photos
    # the thin ISSF rings blur into a flat profile, where some step always fits by chance.
    lines = first + step * np.arange(nj)
    gaps = np.r_[(1 + first) / 2, lines[1:] - step / 2]
    separation = np.nanmin(_sample(prof, drho, lines)) / max(np.nanmax(_sample(prof, drho, gaps)), 1.0)
    if nj < _ALT_MIN_RINGS or not separation >= _ALT_MIN_SEPARATION:
        return None

    issf_lines = 1 + ISSF_STEP * np.arange(1, 7)
    L = _sample(prof, drho, issf_lines)
    M = _sample(prof, drho, issf_lines - ISSF_STEP / 2)
    n_ok = int(np.argmin(np.append(~np.isnan(L) & ~np.isnan(M), False)))
    issf = float(np.mean(L[:n_ok]) - np.mean(M[:n_ok])) * n_ok ** _RING_COUNT_POW if n_ok >= 2 else 0.0
    if (contrast < _ALT_MIN_CONTRAST * nj ** _RING_COUNT_POW or contrast < _ALT_GAIN * max(issf, 0.0)
            or (abs(step / ISSF_STEP - 1) < _ALT_MIN_STEP_DIFF and abs(first - 1 - step) < 0.1 * step)):
        return None

    m, step_in = _fit_inner(prof, drho, step)
    if abs(step / ISSF_STEP - 1) < _ISSF_LIKE_STEP and m != 3:
        return None  # ISSF-like spacing: only trust it with the ISSF bull (zones 7-10) inside
    bull_zone = 10 - m
    n_out = bull_zone - 1 if truncated else min(nj, bull_zone - 1)
    ratios = {bull_zone: 1.0}
    for j in range(1, m + 1):
        ratios[bull_zone + j] = _snap(fine, drho, 1 - j * step_in, 0.2 * step_in)
    for j in range(n_out):
        ratios[bull_zone - 1 - j] = _snap(fine, drho, first + j * step, 0.3 * step)
    # keep the radii strictly ordered after snapping
    prev = 0.0
    for n in sorted(ratios, reverse=True):
        ratios[n] = max(ratios[n], prev + 0.02)
        prev = ratios[n]
    return {"ratios": ratios, "step": round(step, 3), "bull_zone": bull_zone,
            "contrast": round(contrast, 1), "issf_contrast": round(issf, 1)}


def detect_by_bull(frame: np.ndarray, template: str = DEFAULT_TEMPLATE,
                   max_dim: int = 960) -> Optional[dict]:
    """
    Calibration dict with elliptical zones {score, cx, cy, rx, ry, angle},
    or None if no convincing bull was found.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    found = find_black_ellipse(small)
    if found is None or found[1] < _MIN_SHAPE:
        return None
    (cx, cy), (d1, d2), ang = found[0]
    ratios = TEMPLATES.get(template)
    fit = fit_rings(small, found[0]) if template in (DEFAULT_TEMPLATE, FITTED_TEMPLATE) else None
    if fit is not None:
        ratios, template = fit["ratios"], FITTED_TEMPLATE
    elif ratios is None:
        ratios, template = TEMPLATES[DEFAULT_TEMPLATE], DEFAULT_TEMPLATE
    inv = 1.0 / scale
    cx, cy, a, b = cx * inv, cy * inv, d1 / 2 * inv, d2 / 2 * inv
    zones = [
        # sub-pixel floats: the 10-ring is only ~10 px wide on a typical photo
        {"score": n, "cx": round(cx, 1), "cy": round(cy, 1),
         "rx": round(max(1.0, a * ratios[n]), 1), "ry": round(max(1.0, b * ratios[n]), 1),
         "angle": round(float(ang), 2)}
        for n in sorted(ratios, reverse=True)
    ]
    return {
        "cx": int(round(cx)),
        "cy": int(round(cy)),
        "outer_radius": int(round(max(a, b) * ratios[min(ratios)])),
        "zones": zones,
        "frame_shape": [h, w],
        "auto_detected": True,
        "method": "black_ellipse",
        "template": template,
        **({"ring_step": fit["step"], "bull_zone": fit["bull_zone"]} if fit else {}),
    }
