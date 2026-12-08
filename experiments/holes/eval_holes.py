"""Классический детектор пробоин против YOLOv8m на KNSA и Project BAT.

Классический метод учится на тех же частях, что и YOLO: train+valid KNSA и train BAT
(по одной копии каждого исходного фото — аугментированные дубли Roboflow не берутся;
отрицательные кандидаты прорежены до --neg-frac). Порог — по кросс-валидации с группировкой
по исходному фото (5 частей). Сравнение — на test каждого датасета. Часть фото KNSA test лежит
в BAT train (датасеты пересекаются, см. leak_check.py); --clean-test оставляет только чистые фото.
Порог YOLO подбирается по valid обоих датасетов (BAT valid в обучении классики не участвует).

    ../../.venv-exp/bin/python eval_holes.py \
        --data "~/Documents/9. CODE/KNSA-shooting-target" "~/Documents/9. CODE/Project-BAT-v30" \
        --yolo preds_yolo.json preds_yolo_bat.json --out results
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibration"))
sys.path.insert(0, str(HERE.parents[1] / "shooting_recognition"))
import holes_classic as HC  # noqa: E402
from calibration.auto_detect import get_score_touch_rule  # noqa: E402
from calibration.black_ellipse import detect_by_bull  # noqa: E402
from eval_calibration import load_dataset  # noqa: E402


def gt_holes(item, W, H):
    """[(x, y, допуск совпадения, r, очко)] в пикселях исходного кадра."""
    out = []
    for s, xc, yc, w, h in item["holes"]:
        out.append((xc * W, yc * H, max(3.0, 0.5 * max(w * W, h * H)), 0.25 * (w * W + h * H), s))
    return out


def match(preds, gts):
    """preds: [(x, y, score, ...)] → список (score, tp) и число найденных GT."""
    used, res = set(), []
    for p in sorted(preds, key=lambda t: -t[2]):
        best, bd = None, 1e9
        for j, g in enumerate(gts):
            if j in used:
                continue
            d = math.hypot(p[0] - g[0], p[1] - g[1])
            if d <= g[2] and d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
        res.append((p[2], best is not None))
    return res, len(used)


def prf(preds_by_img, gts_by_img, thr):
    tp = fp = n_gt = 0
    for k, gts in gts_by_img.items():
        res, _ = match([p for p in preds_by_img.get(k, []) if p[2] >= thr], gts)
        t = sum(1 for _, ok in res if ok)
        tp += t; fp += len(res) - t; n_gt += len(gts)
    P = tp / max(tp + fp, 1); R = tp / max(n_gt, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9), tp, fp, n_gt


def ap(preds_by_img, gts_by_img):
    allres, n_gt = [], 0
    for k, gts in gts_by_img.items():
        res, _ = match(preds_by_img.get(k, []), gts)
        allres += res; n_gt += len(gts)
    allres.sort(key=lambda t: -t[0])
    tps = np.cumsum([ok for _, ok in allres]); fps = np.cumsum([not ok for _, ok in allres])
    rec = tps / max(n_gt, 1); prec = tps / np.maximum(tps + fps, 1)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def best_thr(preds, gts, grid):
    return max(grid, key=lambda t: prf(preds, gts, t)[2])


def score_sum(holes, zones):
    return sum(get_score_touch_rule(x, y, r, zones) for x, y, _, r in holes)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", nargs="+", required=True)
    ap_.add_argument("--yolo", nargs="+", default=["preds_yolo.json"])
    ap_.add_argument("--out", default="results")
    ap_.add_argument("--neg-frac", type=float, default=0.3, help="доля отрицательных кандидатов в обучении")
    ap_.add_argument("--clean-test", action="store_true",
                     help="оставить в test только фото, чьих источников нет в train/valid ни одного датасета "
                          "(как в leak_check.py)")
    args = ap_.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    yolo = {}
    for y in args.yolo:
        yolo.update(json.load(open(y)))

    items = []
    for dpath in args.data:
        dd = Path(os.path.expanduser(dpath))
        tag = "KNSA" if "KNSA" in dd.name else ("BAT" if "BAT" in dd.name else dd.name)
        seen = set()
        for it in load_dataset(dd):
            it["ds"] = tag
            if it["split"] == "train" and tag != "KNSA":
                # одна копия на исходное фото (у KNSA train берём всё — как раньше, для сопоставимости)
                if it["source"] in seen:
                    continue
                seen.add(it["source"])
            items.append(it)

    if args.clean_test:
        def group(source):  # кадры одного видео — одна группа (как в leak_check.py)
            return re.sub(r"_\d{2}$", "", source)
        seen_all = {group(i["source"]) for i in items if i["split"] in ("train", "valid")}
        before = sum(i["split"] == "test" for i in items)
        items = [i for i in items if i["split"] != "test" or group(i["source"]) not in seen_all]
        print(f"очищенный test: {sum(i['split'] == 'test' for i in items)} фото из {before}")

    # ── кандидаты и разметка ─────────────────────────────────────────────
    data = []
    t_all = time.perf_counter()
    for it in items:
        img = cv2.imread(it["path"]); H, W = img.shape[:2]
        t0 = time.perf_counter()
        prep = HC.prepare(img)
        cands = HC.candidates(prep) if prep else []
        t_cand = (time.perf_counter() - t0) * 1000
        gts = gt_holes(it, W, H)
        k = prep["k"] if prep else 1.0
        labels, used = [], set()
        for c in cands:
            ok = False
            for j, g in enumerate(gts):
                if j not in used and math.hypot(c["x"] / k - g[0], c["y"] / k - g[1]) <= g[2]:
                    ok = True; used.add(j); break
            labels.append(int(ok))
        data.append({"it": it, "prep": prep, "cands": cands, "y": labels, "gts": gts,
                     "found": len(used), "ms": t_cand, "img": img if it["split"] == "test" else None})
    print(f"кандидаты: {len(data)} фото за {time.perf_counter() - t_all:.0f} с")

    def part(ds, s):
        return [d for d in data if d["it"]["ds"] == ds and d["it"]["split"] == s]

    tags = sorted({d["it"]["ds"] for d in data})
    for ds in tags:
        for s in ("train", "valid", "test"):
            P_ = part(ds, s)
            if not P_:
                continue
            n_g = sum(len(d["gts"]) for d in P_); n_c = sum(len(d["cands"]) for d in P_)
            print(f"{ds} {s}: фото {len(P_)}, пробоин {n_g}, кандидатов {n_c / len(P_):.0f}/фото, "
                  f"полнота кандидатов {sum(d['found'] for d in P_) / max(n_g, 1):.1%}, "
                  f"без яблока {sum(1 for d in P_ if d['prep'] is None)}")

    # ── обучение ──────────────────────────────────────────────────────────
    fit_ds = part("KNSA", "train") + part("KNSA", "valid") + [d for ds in tags if ds != "KNSA" for d in part(ds, "train")]
    X = np.array([HC.vector(c) for d in fit_ds for c in d["cands"]])
    y = np.array([v for d in fit_ds for v in d["y"]])
    groups = np.array([f'{d["it"]["ds"]}/{d["it"]["source"]}' for d in fit_ds for _ in d["cands"]])
    keep = (y == 1) | (rng.random(len(y)) < args.neg_frac)
    print(f"обучение: {len(fit_ds)} фото, кандидатов {len(y)} (в обучение {keep.sum()}), пробоин-кандидатов {y.sum()}")
    models = {
        "лес": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=0),
        "бустинг": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                          class_weight="balanced", random_state=0),
    }
    oof, clfs = {}, {}
    for mname, make in models.items():
        t0 = time.perf_counter()
        o = np.zeros(len(y))
        for tr_i, va_i in GroupKFold(n_splits=5).split(X, y, groups):
            tr_i = tr_i[keep[tr_i]]
            o[va_i] = make().fit(X[tr_i], y[tr_i]).predict_proba(X[va_i])[:, 1]
        oof[mname] = o
        clfs[mname] = make().fit(X[keep], y[keep])
        print(f"{mname}: обучение + кросс-валидация {time.perf_counter() - t0:.0f} с")
    names = HC.FEATURES + [f"px{i}" for i in range(HC.PATCH ** 2)]
    imp = sorted(zip(clfs["лес"].feature_importances_, names), reverse=True)
    print(f"доля важности у фрагмента: {sum(v for v, n in imp if n.startswith('px')):.2f}; "
          "лучшие: " + ", ".join(f"{n} {v:.2f}" for v, n in imp[:6]))

    def classic_preds(ds, clf=None, probs=None):
        res, pos = {}, 0
        for d in ds:
            n = len(d["cands"])
            if not n:
                res[d["it"]["path"]] = []; continue
            t0 = time.perf_counter()
            if probs is None:
                p = clf.predict_proba(np.array([HC.vector(c) for c in d["cands"]]))[:, 1]
            else:
                p = probs[pos:pos + n]; pos += n
            k = d["prep"]["k"]
            dets = [(c["x"] / k, c["y"] / k, float(pi), c["r"] / k) for c, pi in zip(d["cands"], p) if pi >= 0.05]
            res[d["it"]["path"]] = HC.nms(dets, HC.HOLE_R * d["prep"]["R"] * 1.5)
            d["ms_total"] = d["ms"] + (time.perf_counter() - t0) * 1000
        return res

    def yolo_preds(ds):
        res = {}
        for d in ds:
            bx = yolo[os.path.basename(d["it"]["path"])]["boxes"]
            res[d["it"]["path"]] = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4], 0.25 * (b[2] - b[0] + b[3] - b[1]))
                                    for b in bx]
        return res

    def gts_of(ds):
        return {d["it"]["path"]: d["gts"] for d in ds}

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    valid_all = [d for ds in tags for d in part(ds, "valid")]
    thr_y = best_thr(yolo_preds(valid_all), gts_of(valid_all), grid)
    thr_c = {m: best_thr(classic_preds(fit_ds, probs=oof[m]), gts_of(fit_ds), grid) for m in models}

    summary = []
    for ds in tags:
        test = part(ds, "test")
        if not test:
            continue
        g = gts_of(test)
        yo = yolo_preds(test)
        rows = [(f"Классический: DoH + признаки + {m}", classic_preds(test, clfs[m]), thr_c[m]) for m in models]
        rows += [("YOLOv8m, порог приложения 0,35", yo, 0.35), ("YOLOv8m, порог по valid", yo, thr_y)]
        print(f"\n=== {ds} test: {len(test)} фото, {sum(len(v) for v in g.values())} пробоин ===")
        print(f"{'метод':<38}{'порог':>6}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'TP':>6}{'FP':>6}{'|ош.суммы|':>11}{'точн.сумм':>10}")
        calib = {d["it"]["path"]: detect_by_bull(d["img"]) for d in test}
        for name, preds, thr in rows:
            P, R, F, tp, fp, n = prf(preds, g, thr)
            A = ap(preds, g)
            errs = []
            for d in test:
                c = calib[d["it"]["path"]]
                zones = c["zones"] if c else []
                pr = [p for p in preds[d["it"]["path"]] if p[2] >= thr]
                errs.append(score_sum(pr, zones) - sum(h[4] for h in d["gts"]))
            errs = np.array(errs)
            print(f"{name:<38}{thr:>6.2f}{P:>7.1%}{R:>7.1%}{F:>7.1%}{A:>7.1%}{tp:>6}{fp:>6}"
                  f"{np.mean(np.abs(errs)):>11.1f}{np.mean(errs == 0):>10.0%}")
            summary.append({"dataset": ds, "method": name, "thr": float(thr), "P": P, "R": R, "F1": F, "AP": A,
                            "TP": tp, "FP": fp, "sum_mae": float(np.mean(np.abs(errs))),
                            "sum_exact": float(np.mean(errs == 0))})
        ms_c = np.median([d.get("ms_total", d["ms"]) for d in test])
        ms_y = np.median([yolo[os.path.basename(d["it"]["path"])]["ms"] for d in test])
        print(f"время на фото (медиана): классический {ms_c:.0f} мс (CPU), YOLOv8m {ms_y:.0f} мс (устройство, на котором считались предсказания)")

        tiles = []
        for d in test[:12]:
            img = d["img"].copy()
            for h_ in d["gts"]:
                cv2.circle(img, (int(h_[0]), int(h_[1])), int(h_[2]) + 3, (0, 0, 255), 1)
            for p in rows[0][1][d["it"]["path"]]:
                if p[2] >= thr_c["лес"]:
                    cv2.circle(img, (int(p[0]), int(p[1])), int(p[3]), (0, 200, 0), 2)
            for p in yo[d["it"]["path"]]:
                if p[2] >= 0.35:
                    cv2.rectangle(img, (int(p[0] - p[3]), int(p[1] - p[3])), (int(p[0] + p[3]), int(p[1] + p[3])),
                                  (255, 80, 0), 1)
            tiles.append(cv2.resize(img, (400, 400)))
        while len(tiles) % 4:
            tiles.append(np.zeros((400, 400, 3), np.uint8))
        cv2.imwrite(str(out / f"test_overlay_{ds}.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    json.dump({"summary": summary, "importance": [(n, float(v)) for v, n in imp[:30]]},
              open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print("итоги:", out / "summary.json")


if __name__ == "__main__":
    main()
