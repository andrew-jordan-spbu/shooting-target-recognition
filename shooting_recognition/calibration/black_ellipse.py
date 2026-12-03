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
    inv = 1.0 / scale
    cx, cy, a, b = cx * inv, cy * inv, d1 / 2 * inv, d2 / 2 * inv
    ratios = TEMPLATES[template]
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
    }
