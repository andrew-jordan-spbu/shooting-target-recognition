"""Grid search of the circular Hough baseline on val (IDRiD val + DDR val), best F1 over score thresholds."""
import itertools
import json
import time

import cv2

import eval_ma as ev
import ma_classic as mc

items = [i for i in json.load(open("data/norm/index.json")) if i["split"] == "val"]
items = [i for i in items if i["ds"] == "idrid"] + [i for i in items if i["ds"] == "ddr"][:40]
data = [(i,) + ev.load(i) for i in items]
enh = {i["id"]: mc.cht_map(im, m) for i, im, m in data}


def run(p1, p2, rmin, rmax, blur):
    out = {}
    for i, im, m in data:
        e = enh[i["id"]]
        b = cv2.GaussianBlur(e, (0, 0), blur) if blur else e
        c = cv2.HoughCircles(b, cv2.HOUGH_GRADIENT, dp=1, minDist=5, param1=p1, param2=p2,
                             minRadius=rmin, maxRadius=rmax)
        o = []
        if c is not None:
            for x, y, r in c[0]:
                xi, yi = int(x), int(y)
                if 0 <= yi < m.shape[0] and 0 <= xi < m.shape[1] and m[yi, xi]:
                    patch = e[max(0, yi - int(r)):yi + int(r) + 1, max(0, xi - int(r)):xi + int(r) + 1]
                    o.append((float(x), float(y), float(patch.mean()) / 255, float(r)))
        out[i["id"]] = o
    return out


res = []
grid = list(itertools.product((40, 80, 150), (10, 13, 16, 20, 25, 30), ((2, 8), (3, 11)), (0, 1.0)))
t0 = time.time()
for k, (p1, p2, rr, blur) in enumerate(grid, 1):
    pv = run(p1, p2, rr[0], rr[1], blur)
    thr = ev.best_thr(pv, items)
    m = ev.evaluate(pv, items, thr)
    n = sum(len(v) for v in pv.values()) / len(items)
    res.append((round(m["F1"], 4), p1, p2, rr, blur, round(m["P"], 3), round(m["R"], 3), round(m["AP"], 3), int(n)))
    print(f"{k}/{len(grid)} {time.time() - t0:.0f}s F1 {m['F1']:.3f} p1={p1} p2={p2} r={rr} blur={blur} окружностей/снимок {n:.0f}", flush=True)
print("ЛУЧШИЕ:")
for r in sorted(res, reverse=True)[:8]:
    print(r)
json.dump(sorted(res, reverse=True), open("results/cht_grid.json", "w"))
