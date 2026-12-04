"""Ensemble of two MA detectors (e.g. YOLOv8m + RT-DETR-L) on the same normalised photos.

Detections of the two models closer than PAIR_TOL px are paired one-to-one (greedy by distance) and
merged into one point (mean position); unpaired detections are kept. The two confidences live on
different scales (thresholds ≈ 0.08 for YOLO and ≈ 0.45 for RT-DETR), so each is first mapped to its
percentile among that model's val detections (ECDF fitted on val only); a missing model contributes 0.

Scores:
  mean  — (pA + pB) / 2: agreement of both models ranks first; no fitted weights;
  stack — logistic regression on [pA, pB, pA·pB] fitted on val detections labelled with eval_ma's
          matching rule (the detectors never trained on val).
Each mode writes JSON id → [[x, y, score, r]] for val and test; eval_ma.py picks the threshold on val.

    python ensemble_ma.py --a results/preds_yolo_ma.json --b results/preds_rtdetr_ma.json \
        --out results/preds_ens   # → results/preds_ens_mean.json, results/preds_ens_stack.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

from eval_ma import TOL_MIN

PAIR_TOL = 6.0       # px: half of the median MA diameter (≈ 11–12 px after normalisation)


def ecdf(values):
    v = np.sort(np.asarray(values, np.float64))
    return lambda x: np.searchsorted(v, x, side="right") / max(len(v), 1)


def pair(a, b):
    """→ list of (ia | None, ib | None) covering every detection of a and b once."""
    if not a or not b:
        return [(i, None) for i in range(len(a))] + [(None, j) for j in range(len(b))]
    ta = np.asarray([[p[0], p[1]] for p in a]); tb = np.asarray([[p[0], p[1]] for p in b])
    cand = cKDTree(ta).query_ball_tree(cKDTree(tb), r=PAIR_TOL)
    edges = sorted((math.hypot(*(ta[i] - tb[j])), i, j) for i, js in enumerate(cand) for j in js)
    ua, ub, out = set(), set(), []
    for _, i, j in edges:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); out.append((i, j))
    out += [(i, None) for i in range(len(a)) if i not in ua] + [(None, j) for j in range(len(b)) if j not in ub]
    return out


def fuse(a, b, fa, fb):
    """→ points [[x, y, r]] and features [[pA, pB]]."""
    pts, feats = [], []
    for i, j in pair(a, b):
        ps = [p for p in ((a[i] if i is not None else None), (b[j] if j is not None else None)) if p is not None]
        x = float(np.mean([p[0] for p in ps])); y = float(np.mean([p[1] for p in ps]))
        r = float(max(p[3] if len(p) > 3 else 3.0 for p in ps))
        pts.append([x, y, r])
        feats.append([float(fa(a[i][2])) if i is not None else 0.0, float(fb(b[j][2])) if j is not None else 0.0])
    return pts, np.asarray(feats, np.float64).reshape(-1, 2)


def labels(pts, scores, gts):
    """Per-detection TP flags with eval_ma's rule (greedy by score, tol = max(5 px, MA diameter))."""
    y = np.zeros(len(pts), bool)
    if not pts or not gts:
        return y
    g = np.asarray(gts, np.float64); tol = np.maximum(TOL_MIN, g[:, 2])
    near = cKDTree(g[:, :2]).query_ball_point(np.asarray([p[:2] for p in pts]), r=float(tol.max()))
    used = np.zeros(len(g), bool)
    for i in np.argsort(-np.asarray(scores)):
        best, bd = -1, math.inf
        for j in near[i]:
            d = math.hypot(pts[i][0] - g[j, 0], pts[i][1] - g[j, 1])
            if not used[j] and d <= tol[j] and d < bd:
                best, bd = j, d
        if best >= 0:
            used[best] = True; y[i] = True
    return y


def design(f):
    return np.column_stack([f, f[:, 0] * f[:, 1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", default="data/norm")
    ap.add_argument("--a", required=True, help="preds JSON of model A (val + test)")
    ap.add_argument("--b", required=True, help="preds JSON of model B (val + test)")
    ap.add_argument("--out", default="results/preds_ens", help="output prefix")
    a = ap.parse_args()
    items = [i for i in json.load(open(Path(a.norm) / "index.json")) if i["split"] in ("val", "test")]
    pa, pb = json.load(open(a.a)), json.load(open(a.b))
    val = [i for i in items if i["split"] == "val"]
    fa = ecdf([p[2] for i in val for p in pa.get(i["id"], [])])
    fb = ecdf([p[2] for i in val for p in pb.get(i["id"], [])])
    fused = {i["id"]: fuse(pa.get(i["id"], []), pb.get(i["id"], []), fa, fb) for i in items}

    xs, ys = [], []
    for it in val:
        pts, f = fused[it["id"]]
        xs.append(design(f)); ys.append(labels(pts, f.mean(1), it["ma"]))
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack(xs), np.concatenate(ys))
    print("stack: coef", np.round(clf.coef_[0], 3).tolist(), "intercept", round(float(clf.intercept_[0]), 3))

    for mode in ("mean", "stack"):
        out = {}
        for it in items:
            pts, f = fused[it["id"]]
            s = f.mean(1) if mode == "mean" else (clf.predict_proba(design(f))[:, 1] if len(f) else np.zeros(0))
            out[it["id"]] = [[p[0], p[1], round(float(v), 5), p[2]] for p, v in zip(pts, s)]
        path = f"{a.out}_{mode}.json"
        json.dump(out, open(path, "w"))
        both = sum(int((f > 0).all(1).sum()) for _, f in fused.values())
        total = sum(len(f) for _, f in fused.values())
        print(f"{mode}: {path}; points {total}, found by both models {both}")


if __name__ == "__main__":
    main()
