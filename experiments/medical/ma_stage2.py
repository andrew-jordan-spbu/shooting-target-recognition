"""Second stage for microaneurysm (MA) detection: re-score high-recall YOLO candidates.

Stage 1 = YOLO with a very low threshold (conf >= 0.01): ~93 % of MAs on IDRiD and ~85 % on DDR are
already among its detections, but the ranking is poor. Stage 2 re-scores every candidate with
gradient boosting on hand-crafted features suggested by a CV expert:

  * polynomial background + centred convolution: the background around a point is fitted with a
    2-D quadratic on a ring (the MA itself is excluded); the residual is ~0 on any smooth background
    and spikes on a small dark blob. A zero-mean Gaussian (matched filter) on the residual, normalised
    by the local residual noise, gives an SNR per scale;
  * "emulate and subtract": a 2-D Gaussian is fitted to the residual patch (amplitude, sigmas,
    ellipticity) and subtracted; the energy left over separates round MAs from vessel pieces and
    haemorrhage edges;
  * colour in YCrCb and Lab (MA is red, pigment is brown);
  * anatomy: distance to the nearest vessel, to the optic disc and to the fovea, radius in the FOV.

The classifier is trained on val candidates (YOLO never trained on val); the decision threshold
comes from out-of-fold val predictions; metrics are reported on test with eval_ma. preds_stage2.json
holds the test scores and the out-of-fold val scores (for thresholds and ensemble_ma.py).

    python ma_stage2.py --yolo results/preds_yolo_ma.json --out results/stage2
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import eval_ma as ev
from ma_data import R_NORM
from ma_classic import RING, ring_poly_kernel
from ma_extra import distractor_maps

STAGE1_CONF = 0.01
SIGMAS = (1.5, 2.2, 3.2)
PATCH = 15                # residual patch for the Gaussian fit
FEAT_GROUPS = {
    "yolo": ["conf", "box_r"],
    "poly": ["res", "res_n"] + [f"mf{s}" for s in SIGMAS] + [f"snr{s}" for s in SIGMAS] + ["mf_best_s"],
    "fit": ["g_amp", "g_sx", "g_sy", "g_ecc", "g_left", "g_left_n", "g_off"],
    "color": ["Y", "Cr", "Cb", "L", "A", "B", "dY", "dCr", "dCb", "dA", "g_in", "r_in", "rg"],
    "anat": ["ves", "d_ves", "bright", "d_disc", "d_fovea", "rho"],
}


# ── feature maps ────────────────────────────────────────────────────────

def zero_mean_gauss(s):
    r = int(math.ceil(3 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    g = g - g.mean()
    return (g / np.sqrt((g ** 2).sum())).astype(np.float32)


def maps(im, mask):
    g = im[:, :, 1].astype(np.float32)
    fill = float(np.median(g[mask]))
    g = np.where(mask, g, fill)
    inv = 255.0 - g                                         # dark on light → bright spike
    res = inv - cv2.filter2D(inv, -1, ring_poly_kernel(), borderType=cv2.BORDER_REFLECT)
    noise = cv2.blur(np.abs(res), (41, 41)) * 1.25 + 1e-3   # ≈ local std of the residual
    mf = {s: cv2.filter2D(res, -1, zero_mean_gauss(s)) for s in SIGMAS}
    ves, bright, (dox, doy) = distractor_maps(im, mask)
    vessel = (ves > 0.35) & mask
    d_ves = ndimage.distance_transform_edt(~vessel).astype(np.float32)
    # fovea: darkest large region of the posterior pole, away from the disc
    big = cv2.GaussianBlur(g, (0, 0), 45)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    far = (np.hypot(xx - dox, yy - doy) > 0.35 * R_NORM) & (np.hypot(xx - w / 2, yy - h / 2) < 0.55 * R_NORM)
    big = np.where(far & mask, big, np.inf)
    fy, fx = np.unravel_index(int(np.argmin(big)), big.shape)
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    return {"res": res, "noise": noise, "mf": mf, "ves": ves, "bright": bright, "d_ves": d_ves,
            "disc": (dox, doy), "fovea": (fx, fy), "ycc": ycc, "lab": lab, "im": im}


def gauss_fit(patch):
    """Moments fit of a 2-D Gaussian to the positive residual; returns params and what is left."""
    p = np.clip(patch, 0, None)
    s = p.sum()
    hp = patch.shape[0] // 2
    if s <= 1e-6:
        return [0, 0, 0, 0, float((patch ** 2).sum()), 1.0, 0]
    yy, xx = np.mgrid[-hp:hp + 1, -hp:hp + 1].astype(np.float32)
    mx, my = (p * xx).sum() / s, (p * yy).sum() / s
    cxx = (p * (xx - mx) ** 2).sum() / s
    cyy = (p * (yy - my) ** 2).sum() / s
    cxy = (p * (xx - mx) * (yy - my)).sum() / s
    ev_ = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    sx, sy = math.sqrt(max(ev_[1], 1e-3)), math.sqrt(max(ev_[0], 1e-3))
    det = cxx * cyy - cxy ** 2
    if det <= 1e-6:
        return [0, sx, sy, 1, float((patch ** 2).sum()), 1.0, math.hypot(mx, my)]
    ic = np.linalg.inv(np.array([[cxx, cxy], [cxy, cyy]]))
    dx, dy = xx - mx, yy - my
    shape = np.exp(-0.5 * (ic[0, 0] * dx * dx + 2 * ic[0, 1] * dx * dy + ic[1, 1] * dy * dy))
    amp = float((patch * shape).sum() / max((shape ** 2).sum(), 1e-6))
    left = patch - amp * shape                                # emulate the MA and subtract it
    e_left, e_all = float((left ** 2).sum()), float((patch ** 2).sum()) + 1e-6
    return [amp, sx, sy, 1 - sy / sx, e_left, e_left / e_all, math.hypot(mx, my)]


def features(cands, M, ds):
    res, noise, mf = M["res"], M["noise"], M["mf"]
    h, w = res.shape
    hp = PATCH // 2
    resp = np.pad(res, hp, mode="reflect")
    rows = []
    for x, y, conf, r in cands:
        xi, yi = int(min(max(round(x), 0), w - 1)), int(min(max(round(y), 0), h - 1))
        n = float(noise[yi, xi])
        mfs = [float(mf[s][yi - 1:yi + 2, xi - 1:xi + 2].max()) if 0 < yi < h - 1 and 0 < xi < w - 1
               else float(mf[s][yi, xi]) for s in SIGMAS]
        patch = resp[yi:yi + PATCH, xi:xi + PATCH]
        fit = gauss_fit(patch / n)
        y0, y1, x0, x1 = max(0, yi - 2), yi + 3, max(0, xi - 2), xi + 3
        Y0, Y1, X0, X1 = max(0, yi - 9), yi + 10, max(0, xi - 9), xi + 10
        cin = M["ycc"][y0:y1, x0:x1].reshape(-1, 3).mean(0)
        cout = M["ycc"][Y0:Y1, X0:X1].reshape(-1, 3).mean(0)
        lin = M["lab"][y0:y1, x0:x1].reshape(-1, 3).mean(0)
        lout = M["lab"][Y0:Y1, X0:X1].reshape(-1, 3).mean(0)
        bgr = M["im"][y0:y1, x0:x1].reshape(-1, 3).mean(0)
        f = {"conf": conf, "box_r": r, "res": float(res[yi, xi]), "res_n": float(res[yi, xi]) / n,
             **{f"mf{s}": v for s, v in zip(SIGMAS, mfs)}, **{f"snr{s}": v / n for s, v in zip(SIGMAS, mfs)},
             "mf_best_s": float(SIGMAS[int(np.argmax(mfs))]),
             "g_amp": fit[0], "g_sx": fit[1], "g_sy": fit[2], "g_ecc": fit[3], "g_left": fit[4],
             "g_left_n": fit[5], "g_off": fit[6],
             "Y": cin[0], "Cr": cin[1], "Cb": cin[2], "L": lin[0], "A": lin[1], "B": lin[2],
             "dY": cin[0] - cout[0], "dCr": cin[1] - cout[1], "dCb": cin[2] - cout[2], "dA": lin[1] - lout[1],
             "g_in": bgr[1], "r_in": bgr[2], "rg": bgr[2] / (bgr[1] + 1),
             "ves": float(M["ves"][yi, xi]), "d_ves": float(M["d_ves"][yi, xi]),
             "bright": float(M["bright"][yi, xi]),
             "d_disc": math.hypot(x - M["disc"][0], y - M["disc"][1]) / R_NORM,
             "d_fovea": math.hypot(x - M["fovea"][0], y - M["fovea"][1]) / R_NORM,
             "rho": math.hypot(x - w / 2, y - h / 2) / R_NORM,
             "ds": float(ds == "ddr")}
        rows.append(f)
    return rows


# ── main ────────────────────────────────────────────────────────────────

def build(items, preds):
    out = []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        cands = [tuple(p[:4]) for p in preds.get(it["id"], []) if p[2] >= STAGE1_CONF]
        if not cands:
            out.append((it, [], [], np.zeros(0, bool)))
            continue
        im, mask = ev.load(it)
        M = maps(im, mask)
        tp, _ = flags_like(cands, it["ma"])
        out.append((it, cands, features(cands, M, it["ds"]), tp))
        if n % 25 == 0:
            print(f"  {n}/{len(items)} снимков, {time.time() - t0:.0f} с", flush=True)
    return out


def flags_like(preds, gts):
    """Per-candidate TP flags with the eval_ma matching rule (greedy by score)."""
    res = ev.match([(p[0], p[1], p[2], i) for i, p in enumerate(preds)], gts)
    order = sorted(range(len(preds)), key=lambda i: -preds[i][2])
    tp = np.zeros(len(preds), bool)
    for i, (_, ok) in zip(order, res):
        tp[i] = ok
    return tp, None


def matrix(data, cols):
    X, y, g = [], [], []
    for k, (it, cands, rows, tp) in enumerate(data):
        for f, t in zip(rows, tp):
            X.append([f[c] for c in cols]); y.append(t); g.append(k)
    return np.array(X, np.float32), np.array(y, bool), np.array(g)


def to_preds(data, scores):
    out, i = {}, 0
    for it, cands, rows, _ in data:
        out[it["id"]] = [(c[0], c[1], float(s), c[3]) for c, s in zip(cands, scores[i:i + len(cands)])]
        i += len(cands)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--norm", default="data/norm")
    a.add_argument("--yolo", default="results/preds_yolo_ma.json")
    a.add_argument("--out", default="results/stage2")
    a.add_argument("--cache", default=None, help="npz with features (skip recomputation)")
    args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    items = json.load(open(Path(args.norm) / "index.json"))
    preds = json.load(open(args.yolo))
    val = [i for i in items if i["split"] == "val"]
    test = [i for i in items if i["split"] == "test"]
    cache = Path(args.cache or out / f"features_{Path(args.yolo).stem}.json")
    if cache.exists():
        raw = json.load(open(cache))
        idx = {i["id"]: i for i in items}
        unpack = lambda L: [(idx[d["id"]], [tuple(c) for c in d["c"]], d["f"], np.array(d["t"], bool)) for d in L]  # noqa: E731
        dv, dt = unpack(raw["val"]), unpack(raw["test"])
    else:
        print("признаки val…"); dv = build(val, preds)
        print("признаки test…"); dt = build(test, preds)
        pack = lambda D: [{"id": it["id"], "c": [[float(v) for v in x] for x in c], "f": [{k: float(v) for k, v in r.items()} for r in f], "t": t.tolist()} for it, c, f, t in D]  # noqa: E731
        json.dump({"val": pack(dv), "test": pack(dt)}, open(cache, "w"))

    variants = {"только conf YOLO": ["yolo"], "все признаки": list(FEAT_GROUPS),
                "без conf YOLO": [k for k in FEAT_GROUPS if k != "yolo"],
                "без полинома и фильтра": [k for k in FEAT_GROUPS if k != "poly"],
                "без подгонки гауссианы": [k for k in FEAT_GROUPS if k != "fit"],
                "без цвета": [k for k in FEAT_GROUPS if k != "color"],
                "без анатомии": [k for k in FEAT_GROUPS if k != "anat"]}
    summary = {"stage1_conf": STAGE1_CONF, "yolo": args.yolo, "variants": {}}
    # reference: YOLO alone, threshold from val
    base = {}
    for ds in ("idrid", "ddr"):
        pv = {i["id"]: preds.get(i["id"], []) for i in val if i["ds"] == ds}
        pt = {i["id"]: preds.get(i["id"], []) for i in test if i["ds"] == ds}
        thr = ev.best_thr(pv, [i for i in val if i["ds"] == ds])
        base[ds] = ev.evaluate(pt, [i for i in test if i["ds"] == ds], thr)
    summary["variants"]["YOLO (этап 1)"] = base
    for name, groups in variants.items():
        cols = [c for gname in groups for c in FEAT_GROUPS[gname]] + ["ds"]
        Xv, yv, gv = matrix(dv, cols)
        Xt, _, _ = matrix(dt, cols)
        clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,  # noqa: E731
                                                     l2_regularization=1.0, random_state=0)
        oof = np.zeros(len(yv))
        for tr, te in GroupKFold(5).split(Xv, yv, gv):
            oof[te] = clf().fit(Xv[tr], yv[tr]).predict_proba(Xv[te])[:, 1]
        st = clf().fit(Xv, yv).predict_proba(Xt)[:, 1]
        pv_all, pt_all = to_preds(dv, oof), to_preds(dt, st)
        res = {}
        for ds in ("idrid", "ddr"):
            iv = [i for i in val if i["ds"] == ds]; it_ = [i for i in test if i["ds"] == ds]
            thr = ev.best_thr({i["id"]: pv_all.get(i["id"], []) for i in iv}, iv)
            res[ds] = ev.evaluate({i["id"]: pt_all.get(i["id"], []) for i in it_}, it_, thr)
        summary["variants"][name] = res
        if name == "все признаки":
            json.dump({**pv_all, **pt_all}, open(out / "preds_stage2.json", "w"))   # val: out-of-fold scores
            imp = clf().fit(Xv, yv)
            from sklearn.inspection import permutation_importance
            sub = np.random.default_rng(0).choice(len(yv), min(20000, len(yv)), replace=False)
            pi = permutation_importance(imp, Xv[sub], yv[sub], n_repeats=3, random_state=0, scoring="average_precision")
            summary["importance"] = sorted(zip(cols, pi.importances_mean.tolist()), key=lambda t: -t[1])
    print(f"\n{'вариант':26s} | IDRiD F1 / AP / CPM     | DDR F1 / AP / CPM")
    for name, r in summary["variants"].items():
        print(f"{name:26s} | {r['idrid']['F1']:.3f} / {r['idrid']['AP']:.3f} / {r['idrid']['cpm']:.3f} "
              f"| {r['ddr']['F1']:.3f} / {r['ddr']['AP']:.3f} / {r['ddr']['cpm']:.3f}")
    if "importance" in summary:
        print("важность (перестановки, AP):", ", ".join(f"{c} {v:.3f}" for c, v in summary["importance"][:12]))
    json.dump(summary, open(out / f"summary_{Path(args.yolo).stem}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
