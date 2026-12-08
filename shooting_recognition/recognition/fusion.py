"""Fusion of hole detections from two detectors (e.g. YOLOv8m and RT-DETR-L).

Detections of the two models whose centres are closer than the larger half-side of
the two boxes are paired one-to-one, greedily, strongest pair (sum of confidences)
first: RT-DETR keeps weak near-duplicates around a hole, and pairing nearest first
would match the other model's box to a duplicate instead of the real detection.
A pair becomes one hole: the box is the confidence-weighted mean of the two boxes
and the confidence is the mean of the two confidences. A detection found by one
model only keeps its box and gets half of its confidence (the missing model counts
as 0), so holes seen by both models rank first. Both models should run at a low
threshold; the fused list is then filtered by the fused threshold.
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIN_PAIR_DIST = 3.0   # px: tiny boxes still pair when the centres almost coincide


def _center(det: Dict[str, Any]) -> Tuple[float, float]:
    x1, y1, x2, y2 = det["box"]
    return (x1 + x2) / 2, (y1 + y2) / 2


def _half_side(det: Dict[str, Any]) -> float:
    x1, y1, x2, y2 = det["box"]
    return max(x2 - x1, y2 - y1) / 2


def pair_detections(a: Sequence[Dict[str, Any]],
                    b: Sequence[Dict[str, Any]]) -> List[Tuple[Optional[int], Optional[int]]]:
    """→ (index in a | None, index in b | None), every detection of a and b exactly once."""
    edges = []
    for i, da in enumerate(a):
        ax, ay = _center(da)
        for j, db in enumerate(b):
            bx, by = _center(db)
            d = math.hypot(ax - bx, ay - by)
            if d <= max(_half_side(da), _half_side(db), MIN_PAIR_DIST):
                edges.append((-(float(da["confidence"]) + float(db["confidence"])), d, i, j))
    edges.sort()
    used_a, used_b, out = set(), set(), []
    for _, _, i, j in edges:
        if i not in used_a and j not in used_b:
            used_a.add(i); used_b.add(j); out.append((i, j))
    out += [(i, None) for i in range(len(a)) if i not in used_a]
    out += [(None, j) for j in range(len(b)) if j not in used_b]
    return out


def _merge(da: Optional[Dict[str, Any]], db: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    dets = [d for d in (da, db) if d is not None]
    ws = [max(float(d["confidence"]), 1e-6) for d in dets]
    box = [sum(w * d["box"][k] for w, d in zip(ws, dets)) / sum(ws) for k in range(4)]
    box = [int(round(v)) for v in box]
    best = max(dets, key=lambda d: d["confidence"])
    conf = sum(float(d["confidence"]) for d in dets) / 2
    return {
        "score": best.get("score", 0),
        "class": best.get("class", ""),
        "confidence": round(conf, 3),
        "box": box,
        "center": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
        "found_by": len(dets),
    }


def fuse_detections(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]],
                    conf: float = 0.0) -> List[Dict[str, Any]]:
    """Fused holes with confidence ≥ conf, most confident first."""
    fused = [_merge(a[i] if i is not None else None, b[j] if j is not None else None)
             for i, j in pair_detections(a, b)]
    fused = [h for h in fused if h["confidence"] >= conf]
    fused.sort(key=lambda h: -h["confidence"])
    return fused
