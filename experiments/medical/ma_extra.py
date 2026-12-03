"""Extra checks suggested by the reference paper (no GPU, on ready predictions).

1. Distractor filter: drop detections lying on vessels, the optic disc or bright lesions
   (hard exudates). Thresholds chosen on val (best F1), reported on test.
2. Count threshold: score threshold chosen on val for the MA count (±5 %), not for F1.
3. Matching tolerance: metrics with looser matching (×2, ×3 radius) and image-level
   "photo has MA" detection — how much of the gap to the paper is the evaluation alone.

Usage:  python ma_extra.py --norm data/norm --preds results/preds_yolo_ma.json results/preds_blobs.json
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

import eval_ma as ev
from ma_classic import SIGMAS, _gray, _hessian


def distractor_maps(im, mask):
    """Per-pixel maps: vesselness, brightness above background (exudates / disc), disc distance."""
    gray = _gray(im)
    fill = float(np.median(gray[mask]))
    gray[~mask] = fill
    ves = np.zeros(gray.shape, np.float32)
    for s in (2.0, 3.0, 4.5):
        hxx, hyy, hxy = _hessian(gray, s)
        disc = np.sqrt(np.maximum(((hxx - hyy) / 2) ** 2 + hxy ** 2, 0))
        l1, l2 = (hxx + hyy) / 2 + disc, (hxx + hyy) / 2 - disc
        ves = np.maximum(ves, np.where(l1 > 0, l1 - np.maximum(l2, 0), 0))   # dark line: l1 ≫ |l2|
    ves = cv2.GaussianBlur(ves, (0, 0), 2)
    ves /= (np.percentile(ves[mask], 99) + 1e-6)
    bg = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), 51).astype(np.float32)
    bright = cv2.GaussianBlur(np.clip(gray - bg, 0, None), (0, 0), 6)
    bright /= (np.percentile(bright[mask], 99.5) + 1e-6)
    # optic disc: brightest large blob
    big = cv2.GaussianBlur(gray, (0, 0), 40)
    big[~mask] = 0
    oy, ox = np.unravel_index(int(np.argmax(big)), big.shape)
    return ves, bright, (ox, oy)


def features(preds_by, items):
    out = {}
    for it in items:
        ps = preds_by.get(it["id"], [])
        if not ps:
            out[it["id"]] = []
            continue
        im, mask = ev.load(it)
        ves, bright, (ox, oy) = distractor_maps(im, mask)
        h, w = mask.shape
        f = []
        for p in ps:
            x, y = int(min(max(p[0], 0), w - 1)), int(min(max(p[1], 0), h - 1))
            f.append((ves[y, x], bright[y, x], np.hypot(p[0] - ox, p[1] - oy)))
        out[it["id"]] = f
    return out


def apply(preds_by, feats, tv, tb, td):
    return {k: [p for p, (v, b, d) in zip(ps, feats[k]) if v < tv and b < tb and d > td]
            for k, ps in preds_by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", default="data/norm")
    ap.add_argument("--preds", nargs="+", required=True, help="JSON id → dets (yolo) or ds → id → dets")
    ap.add_argument("--out", default="results/extra.json")
    a = ap.parse_args()
    items = json.load(open(Path(a.norm) / "index.json"))
    sel = {(ds, sp): [i for i in items if i["ds"] == ds and i["split"] == sp]
           for ds in ("idrid", "ddr") for sp in ("val", "test")}
    report = {}
    for path in a.preds:
        raw = json.load(open(path))
        name = Path(path).stem.replace("preds_", "")
        flat = {}
        for k, v in raw.items():
            if k in ("idrid", "ddr"):
                flat.update(v)
            else:
                flat[k] = v
        res = {}
        for ds in ("idrid", "ddr"):
            val, test = sel[(ds, "val")], sel[(ds, "test")]
            pv = {i["id"]: flat.get(i["id"], []) for i in val}
            pt = {i["id"]: flat.get(i["id"], []) for i in test}
            r = {}
            # baseline
            thr = ev.best_thr(pv, val)
            r["base"] = ev.evaluate(pt, test, thr)
            # 2. count threshold
            grid = sorted({round(p[2], 3) for ps in pv.values() for p in ps})
            grid = list(np.quantile(grid, np.linspace(0, 1, 120))) if len(grid) > 120 else grid
            mv = ev.match_all(pv, val)
            tc = max(grid, key=lambda t: ev.metrics_at(mv, t)["count_acc"])
            r["count_thr"] = ev.evaluate(pt, test, tc)
            counts_true = np.array([len(i["ma"]) for i in test])
            counts_pred = np.array([sum(1 for p in pt[i["id"]] if p[2] >= tc) for i in test])
            r["count_thr"]["count_mae"] = float(np.mean(np.abs(counts_pred - counts_true)))
            r["count_thr"]["count_r"] = float(np.corrcoef(counts_pred, counts_true)[0, 1])
            # 1. distractor filter (tuned on val)
            fv, ft = features(pv, val), features(pt, test)
            best = (r["base"]["F1"] * 0, None)
            for tv, tb, td in itertools.product((0.3, 0.5, 0.7, 1.0, 9), (0.3, 0.5, 0.7, 1.0, 9), (0, 120, 180, 240)):
                q = apply(pv, fv, tv, tb, td)
                f1 = ev.evaluate(q, val, ev.best_thr(q, val))["F1"]
                if f1 > best[0]:
                    best = (f1, (tv, tb, td))
            tv, tb, td = best[1]
            qv, qt = apply(pv, fv, tv, tb, td), apply(pt, ft, tv, tb, td)
            r["filter"] = ev.evaluate(qt, test, ev.best_thr(qv, val))
            r["filter"]["params"] = {"ves_max": tv, "bright_max": tb, "disc_min_px": td}
            # 1 + 2: filter, then count threshold on the filtered val
            mq = ev.match_all(qv, val)
            gq = sorted({round(p[2], 3) for ps in qv.values() for p in ps})
            gq = list(np.quantile(gq, np.linspace(0, 1, 120))) if len(gq) > 120 else gq
            tq = max(gq, key=lambda t: ev.metrics_at(mq, t)["count_acc"])
            r["filter_count"] = ev.evaluate(qt, test, tq)
            cp = np.array([sum(1 for p in qt[i["id"]] if p[2] >= tq) for i in test])
            r["filter_count"]["count_mae"] = float(np.mean(np.abs(cp - counts_true)))
            r["filter_count"]["count_r"] = float(np.corrcoef(cp, counts_true)[0, 1])
            # 3. looser matching (on the baseline threshold)
            for f in (2, 3):
                old = ev.TOL_MIN
                ev.TOL_MIN = old * f
                # scale the per-MA tolerance too
                test_f = [dict(i, ma=[[x, y, d * f] for x, y, d in i["ma"]]) for i in test]
                r[f"tol_x{f}"] = ev.evaluate(pt, test_f, thr)
                ev.TOL_MIN = old
            # image level: photo has ≥1 MA
            has = np.array([len(i["ma"]) > 0 for i in test])
            pred = np.array([any(p[2] >= thr for p in pt[i["id"]]) for i in test])
            tp, tn = int((has & pred).sum()), int((~has & ~pred).sum())
            r["image_level"] = {"sens": tp / max(1, has.sum()), "spec": tn / max(1, (~has).sum()),
                                "n_pos": int(has.sum()), "n_neg": int((~has).sum())}
            res[ds] = r
            def s(m): return f"P {m['P']:.2f} R {m['R']:.2f} F1 {m['F1']:.3f} счёт±5% {m['count_acc']:.2f}"
            print(f"{name:8s} {ds:5s} база:      {s(r['base'])}")
            print(f"{name:8s} {ds:5s} фильтр:    {s(r['filter'])}  {r['filter']['params']}")
            print(f"{name:8s} {ds:5s} порог-счёт:{s(r['count_thr'])}  MAE {r['count_thr']['count_mae']:.1f} r {r['count_thr']['count_r']:.2f}")
            fc = r["filter_count"]
            print(f"{name:8s} {ds:5s} фильтр+счёт:{s(fc)}  MAE {fc['count_mae']:.1f} r {fc['count_r']:.2f}")
            print(f"{name:8s} {ds:5s} допуск×2:  {s(r['tol_x2'])} | ×3: {s(r['tol_x3'])}")
            il = r["image_level"]
            print(f"{name:8s} {ds:5s} снимок «есть МА»: чувствит. {il['sens']:.2f}, специф. {il['spec']:.2f} "
                  f"(с МА {il['n_pos']}, без {il['n_neg']})", flush=True)
        report[name] = res
    json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
