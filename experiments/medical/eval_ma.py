"""Microaneurysm detection: CHT baseline vs DoH + boosting vs YOLO, on IDRiD and DDR.

Everything is measured on normalised images (make_norm.py). A detection matches an MA if its
centre is within max(TOL_MIN, MA diameter) px; one-to-one, greedy by score.

Metrics per test set: P/R/F1 at the threshold chosen on val (best F1), AP, FROC sensitivity
at 1/2/4/8 false positives per image, and the share of photos whose MA count is right
within ±5 % (the "accuracy" of the reference paper; ±1 MA allowed for small counts).

Usage:
  python eval_ma.py --norm data/norm --methods cht blobs [--yolo preds_yolo_ma.json] --out results
"""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ma_classic import candidates, detect_cht, nms

TOL_MIN = 5.0
FPPI = (1, 2, 4, 8)
CPM_FPPI = (0.125, 0.25, 0.5, 1, 2, 4, 8)   # ROC challenge FROC score (CPM)


def load(item):
    im = cv2.imread(item["img"])
    mask = cv2.imread(item["mask"], cv2.IMREAD_GRAYSCALE) > 0
    return im, mask


def match(preds, gts):
    """preds [(x, y, score, ...)], gts [[x, y, d]] → list of (score, is_tp); greedy by score.
    A KD-tree gives each detection only the MAs within reach, so tens of thousands of
    detections per photo (CHT with low thresholds) are still fast."""
    if not preds:
        return []
    order = sorted(range(len(preds)), key=lambda i: -preds[i][2])
    if not gts:
        return [(preds[i][2], False) for i in order]
    g = np.asarray(gts, np.float64)
    tol = np.maximum(TOL_MIN, g[:, 2])
    tree = cKDTree(g[:, :2])
    pxy = np.asarray([[p[0], p[1]] for p in preds], np.float64)
    near = tree.query_ball_point(pxy, r=float(tol.max()))
    used = np.zeros(len(g), bool)
    out = []
    for i in order:
        best, bd = -1, math.inf
        for j in near[i]:
            if used[j]:
                continue
            d = math.hypot(pxy[i, 0] - g[j, 0], pxy[i, 1] - g[j, 1])
            if d <= tol[j] and d < bd:
                best, bd = j, d
        if best >= 0:
            used[best] = True
        out.append((preds[i][2], best >= 0))
    return out


def match_all(preds_by, items):
    """Match once; thresholds are then swept without re-matching.
    Returns (all (score, tp) sorted by score desc, per-image sorted scores, n_gt per image)."""
    allm, per_img, n_true = [], [], []
    for it in items:
        ps = preds_by.get(it["id"], [])
        allm += match(ps, it["ma"])
        per_img.append(np.sort(np.array([p[2] for p in ps], np.float32)))
        n_true.append(len(it["ma"]))
    allm.sort(key=lambda t: -t[0])
    return allm, per_img, n_true


def metrics_at(m, thr):
    allm, per_img, n_true = m
    n_gt, n_img = sum(n_true), len(n_true)
    sc = np.array([t[0] for t in allm], np.float32)
    tps = np.array([t[1] for t in allm], bool)
    sel = sc >= thr
    tp, fp = int(tps[sel].sum()), int((~tps[sel]).sum())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / n_gt if n_gt else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    count_ok = 0
    for s_, nt in zip(per_img, n_true):
        n_pred = len(s_) - int(np.searchsorted(s_, thr, side="left"))
        count_ok += abs(n_pred - nt) <= max(1, 0.05 * nt)
    # AP (all-point interpolation) and FROC over the whole ranking
    ctp, cfp = np.cumsum(tps), np.cumsum(~tps)
    prec = ctp / np.maximum(ctp + cfp, 1)
    rec = ctp / max(n_gt, 1)
    ap = 0.0
    if len(prec):
        pr = np.maximum.accumulate(prec[::-1])[::-1]
        r = np.concatenate([[0], rec])
        ap = float(np.sum((r[1:] - r[:-1]) * pr))
    froc = {}
    for f in sorted(set(FPPI) | set(CPM_FPPI)):
        ok = cfp <= f * n_img
        froc[f] = float(rec[ok][-1]) if ok.any() else 0.0
    cpm = float(np.mean([froc[f] for f in CPM_FPPI]))
    return {"P": P, "R": R, "F1": F1, "AP": ap, "thr": float(thr), "n_img": n_img, "n_gt": n_gt,
            "froc": {str(f): froc[f] for f in CPM_FPPI}, "froc_mean": float(np.mean([froc[f] for f in FPPI])),
            "cpm": cpm,
            "count_acc": count_ok / n_img if n_img else 0.0}


def evaluate(preds_by, items, thr):
    return metrics_at(match_all(preds_by, items), thr)


def best_thr(preds_by, items):
    """Threshold with the best F1 (computed from one matching, vectorised)."""
    allm, _, n_true = match_all(preds_by, items)
    if not allm:
        return 0.5
    sc = np.array([t[0] for t in allm]); tps = np.array([t[1] for t in allm])
    ctp = np.cumsum(tps); k = np.arange(1, len(sc) + 1)
    f1 = 2 * ctp / (k + sum(n_true))
    last = np.r_[sc[1:] != sc[:-1], True]          # only cut between different scores
    i = int(np.argmax(np.where(last, f1, -1)))
    return float(sc[i])


# ── methods ─────────────────────────────────────────────────────────────

def cand_set(items, with_labels=True, neg_frac=1.0, rng=None):
    Xs, ys, meta = [], [], []
    for it in items:
        im, mask = load(it)
        xy, sig, X = candidates(im, mask)
        if with_labels:
            lab = np.zeros(len(xy), bool)
            used = set()
            for gx, gy, d in it["ma"]:
                if not len(xy):
                    break
                dist = np.hypot(xy[:, 0] - gx, xy[:, 1] - gy)
                for j in np.argsort(dist)[:3]:
                    if dist[j] <= max(TOL_MIN, d) and j not in used:
                        lab[j] = True
                        used.add(j)
                        break
            keep = lab | (rng.random(len(lab)) < neg_frac) if rng is not None else np.ones(len(lab), bool)
            Xs.append(X[keep]); ys.append(lab[keep])
        meta.append((it["id"], xy, sig, X))
    return (np.vstack(Xs) if Xs else None), (np.concatenate(ys) if ys else None), meta


def blobs_preds(clf, meta):
    out = {}
    for iid, xy, sig, X in meta:
        if not len(xy):
            out[iid] = []
            continue
        p = clf.predict_proba(X)[:, 1]
        dets = [(float(x), float(y), float(pi), float(s * 1.41)) for (x, y), s, pi in zip(xy, sig, p) if pi >= 0.01]
        out[iid] = nms(dets, 4.0)
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--norm", default="data/norm")
    ap_.add_argument("--methods", nargs="*", default=["cht", "blobs"])
    ap_.add_argument("--yolo", nargs="*", default=[], help="JSON id → [[x, y, conf, r]] (normalised coords)")
    ap_.add_argument("--train-ds", nargs="+", default=["idrid", "ddr"])
    ap_.add_argument("--neg-frac", type=float, default=0.15)
    ap_.add_argument("--limit", type=int, default=0, help="debug: at most N photos per split")
    ap_.add_argument("--out", default="results")
    a = ap_.parse_args()

    items = json.load(open(Path(a.norm) / "index.json"))
    by = defaultdict(list)
    for it in items:
        by[(it["ds"], it["split"])].append(it)
    if a.limit:
        by = {k: v[:a.limit] for k, v in by.items()}
    train = [i for ds in a.train_ds for i in by.get((ds, "train"), [])]
    val = {ds: by.get((ds, "val"), []) for ds in ("idrid", "ddr")}
    test = {ds: by.get((ds, "test"), []) for ds in ("idrid", "ddr")}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.load(open(out_dir / "summary.json")) if (out_dir / "summary.json").exists() else {}

    def report(name, preds_val, preds_test, extra=None):
        res = {}
        for ds in ("idrid", "ddr"):
            if not test[ds]:
                continue
            thr = best_thr(preds_val[ds], val[ds]) if val[ds] else 0.5
            m = evaluate(preds_test[ds], test[ds], thr)
            m.update(extra or {})
            res[ds] = m
            print(f"{name:8s} {ds:5s} P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} AP {m['AP']:.3f} "
                  f"FROC {m['froc_mean']:.3f} CPM {m['cpm']:.3f} счёт±5% {m['count_acc']:.3f} (порог {thr:.3f})", flush=True)
        summary[name] = res
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=1, ensure_ascii=False)

    if "cht" in a.methods:
        # parameters chosen on val by tune_cht.py (results/cht_grid.json, best F1 first)
        f1, p1, p2, (rmin, rmax), blur = json.load(open(out_dir / "cht_grid.json"))[0][:5]
        print(f"  CHT: param1={p1} param2={p2} r={rmin}–{rmax} blur={blur} (F1 на val {f1:.3f})", flush=True)

        def run(its):
            return {i["id"]: detect_cht(*load(i), p2, p1, rmin, rmax, blur) for i in its}
        t0 = time.time()
        pv = {ds: run(val[ds]) for ds in val}
        pt = {ds: run(test[ds]) for ds in test}
        n = sum(len(v) for v in val.values()) + sum(len(v) for v in test.values())
        report("cht", pv, pt, {"param1": p1, "param2": p2, "r": [rmin, rmax], "blur": blur,
                               "s_per_img": (time.time() - t0) / max(1, n)})
        json.dump(pt, open(out_dir / "preds_cht.json", "w"))

    if "blobs" in a.methods:
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(0)
        t0 = time.time()
        X, y, _ = cand_set(train, True, a.neg_frac, rng)
        print(f"  кандидатов для обучения {len(y)}, из них МА {int(y.sum())} ({time.time() - t0:.0f} с)", flush=True)
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(X, y)
        t1 = time.time()
        pv, pt = {}, {}
        for ds in ("idrid", "ddr"):
            _, _, mv = cand_set(val[ds], False)
            pv[ds] = blobs_preds(clf, mv)
            _, _, mt = cand_set(test[ds], False)
            pt[ds] = blobs_preds(clf, mt)
        n_eval = sum(len(v) for v in val.values()) + sum(len(v) for v in test.values())
        report("blobs", pv, pt, {"s_per_img": (time.time() - t1) / max(1, n_eval), "n_train_cands": int(len(y))})
        json.dump(pt, open(out_dir / "preds_blobs.json", "w"))

    for path in a.yolo:
        preds = json.load(open(path))
        pv = {ds: {i["id"]: preds.get(i["id"], []) for i in val[ds]} for ds in val}
        pt = {ds: {i["id"]: preds.get(i["id"], []) for i in test[ds]} for ds in test}
        report(Path(path).stem.replace("preds_", ""), pv, pt)


if __name__ == "__main__":
    main()
