"""U-Net segmentation of microaneurysms on normalised fundus photos (make_norm.py), MA → local maxima.

The target is a disc of the MA diameter at every annotated MA (the same points eval_ma.py scores).
Training uses 256×256 patches, a share of them (--pos-frac) centred near an MA; per-photo channel
statistics and FOV pixels are computed once (data/norm/unet_stats.pkl), so a step only decodes the photo
and standardises the patches. --arch unet is trained from scratch, --arch yolov8m uses a COCO encoder. Prediction runs the whole photo in overlapping tiles, takes local maxima of
the probability map inside the FOV and writes JSON id → [[x, y, conf, r]] for eval_ma.py --yolo.

    python unet_ma.py train   --norm data/norm --out runs/ma_unet
    python unet_ma.py predict --norm data/norm --weights runs/ma_unet/best.pt --out preds_unet_ma.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ma_classic import preprocess_expert

PATCH = 256
TILE = 1024
MARGIN = 32
TOL_MIN = 5.0        # same matching rule as eval_ma.py
PEAK_WIN = 9         # local-maximum window, px (median MA diameter ≈ 11 px)
MIN_PROB = 0.02
MAX_PER_IMG = 1500


# ── model ────────────────────────────────────────────────────────────────
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(3, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


class YoloUNet(nn.Module):
    """U-Net decoder on the COCO-pretrained YOLOv8m backbone (layers 0–9, strides 2…32) plus a small
    full-resolution branch, so the network starts from the same pretraining as the YOLO detector.
    Expects RGB in [0, 1] (input mode "rgb01")."""
    SKIPS = (0, 2, 4, 6)          # strides 2, 4, 8, 16; layer 9 (SPPF) is the stride-32 bottom

    def __init__(self, weights=None):
        super().__init__()
        from ultralytics import YOLO
        self.enc = YOLO(weights or "yolov8m.yaml").model.model[:10]
        for p_ in self.enc.parameters():
            p_.requires_grad = True
        enc_ch = [48, 96, 192, 384, 576]
        dec_ch = [256, 128, 64, 48]
        self.full = block(3, 32)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        cin = enc_ch[-1]
        for skip, cout in zip(reversed(enc_ch[:-1]), dec_ch):
            self.up.append(nn.ConvTranspose2d(cin, cout, 2, stride=2))
            self.dec.append(block(cout + skip, cout)); cin = cout
        self.up.append(nn.ConvTranspose2d(cin, 32, 2, stride=2))
        self.dec.append(block(64, 32))
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        full = self.full(x)
        skips, y = [], x
        for i, layer in enumerate(self.enc):
            y = layer(y)
            if i in self.SKIPS:
                skips.append(y)
        for up, dec, sk in zip(self.up, self.dec, list(reversed(skips)) + [full]):
            y = dec(torch.cat([up(y), sk], 1))
        return self.head(y)


def build(arch, base=32, weights=None):
    return YoloUNet(weights) if arch == "yolov8m" else UNet(base)


# ── data ─────────────────────────────────────────────────────────────────
def to_input(im, fov, mode="rgb"):
    """BGR uint8 → float32 CHW, per-channel standardised inside the FOV (photos differ in exposure).
    mode="expert": [green, polynomial residual, Cr] from ma_classic.preprocess_expert first."""
    if mode == "rgb01":                      # pretrained YOLO encoder: plain RGB in [0, 1]
        x = im[:, :, ::-1].astype(np.float32) / 255.0
        x[~fov] = 0
        return np.ascontiguousarray(x.transpose(2, 0, 1))
    if mode == "expert":
        im = preprocess_expert(im, fov)
    x = im.astype(np.float32)
    m = fov if fov.any() else np.ones(fov.shape, bool)
    xm = x[m].astype(np.float64)              # float32 sums over millions of pixels drift
    mu, sd = xm.mean(0).astype(np.float32), (xm.std(0) + 1e-3).astype(np.float32)
    x = (x - mu) / sd
    x[~fov] = 0
    return x.transpose(2, 0, 1)


def disc_target(shape, ma):
    t = np.zeros(shape, np.uint8)
    for x, y, d in ma:
        cv2.circle(t, (int(round(x)), int(round(y))), max(1, int(round(d / 2))), 1, -1)
    return t


FOV_SAMPLE = 16384   # FOV pixels kept per photo for the centres of random patches


def photo_stats(items, mode, cache=None):
    """path → (mean, std of the channels inside the FOV or None for rgb01, sample of FOV pixels (y, x)).

    Computed once (the slow full-photo pass of to_input) and cached, so a training step only decodes
    the photo and cuts patches. Only for rgb / rgb01 input: expert input needs the whole photo anyway."""
    import pickle
    have = pickle.load(open(cache, "rb")) if cache and Path(cache).exists() else {}
    rng, todo = np.random.default_rng(0), [it for it in items if (it["img"], mode) not in have]
    for it in todo:
        im = cv2.imread(it["img"])
        fov = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 0
        ys, xs = np.nonzero(fov)
        pick = rng.choice(len(ys), min(FOV_SAMPLE, len(ys)), replace=False) if len(ys) else []
        norm = None
        if mode == "rgb":
            m = fov if fov.any() else np.ones(fov.shape, bool)
            x = im[m].astype(np.float64)
            norm = (x.mean(0).astype(np.float32), (x.std(0) + 1e-3).astype(np.float32))
        have[(it["img"], mode)] = (norm, np.stack([ys[pick], xs[pick]], 1).astype(np.int32))
    if cache and todo:
        pickle.dump(have, open(cache, "wb"))
    return {it["img"]: have[(it["img"], mode)] for it in items}


def patch_input(im, fov, mode, norm):
    """to_input on a crop: same values as cropping to_input of the whole photo (rgb / rgb01)."""
    if mode == "rgb01":
        x = im[:, :, ::-1].astype(np.float32) / 255.0
    else:
        x = (im.astype(np.float32) - norm[0]) / norm[1]
    x[~fov] = 0
    return x.transpose(2, 0, 1)


class Patches(torch.utils.data.Dataset):
    """One item = one photo read once → `k` patches (share `pos_frac` centred near an MA, the rest anywhere
    in the FOV). With `stats` (photo_stats) only the patches are standardised, not the whole photo."""

    def __init__(self, items, k=8, reps=1, mode="rgb", pos_frac=0.5, stats=None):
        self.items, self.k, self.reps, self.mode, self.pos_frac = items, k, reps, mode, pos_frac
        self.stats = stats

    def __len__(self):
        return len(self.items) * self.reps

    def __getitem__(self, idx):
        it = self.items[idx % len(self.items)]
        rng = np.random.default_rng()
        im = cv2.imread(it["img"])
        fov = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 0
        h, w = fov.shape
        if self.stats is None:
            tgt = disc_target(im.shape[:2], it["ma"])
            x = to_input(im, fov, self.mode)
            ys, xs = np.nonzero(fov)
            pts = np.stack([ys, xs], 1)
        else:
            norm, pts = self.stats[it["img"]]
        xb, yb = [], []
        n_pos = int(round(self.k * self.pos_frac))
        for j in range(self.k):
            if j < n_pos and it["ma"]:
                cx, cy, _ = it["ma"][rng.integers(len(it["ma"]))]
                cx += rng.integers(-PATCH // 2 + 16, PATCH // 2 - 16)
                cy += rng.integers(-PATCH // 2 + 16, PATCH // 2 - 16)
            else:
                cy, cx = pts[rng.integers(len(pts))]
            x0 = int(np.clip(cx - PATCH // 2, 0, w - PATCH)); y0 = int(np.clip(cy - PATCH // 2, 0, h - PATCH))
            if self.stats is None:
                px = x[:, y0:y0 + PATCH, x0:x0 + PATCH]; pt = tgt[y0:y0 + PATCH, x0:x0 + PATCH]
            else:
                sl = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
                px = patch_input(im[sl], fov[sl], self.mode, norm)
                pt = disc_target((PATCH, PATCH), [(round(mx) - x0, round(my) - y0, d) for mx, my, d in it["ma"]
                                                  if -d <= mx - x0 < PATCH + d and -d <= my - y0 < PATCH + d])
            if rng.random() < 0.5:
                px, pt = px[:, :, ::-1], pt[:, ::-1]
            if rng.random() < 0.5:
                px, pt = px[:, ::-1], pt[::-1]
            r = rng.integers(4)
            px, pt = np.rot90(px, r, (1, 2)), np.rot90(pt, r)
            gain = rng.uniform(0.85, 1.15, (3, 1, 1)).astype(np.float32)
            shift = rng.normal(0, 0.03 if self.mode == "rgb01" else 0.1, (3, 1, 1)).astype(np.float32)
            xb.append(np.ascontiguousarray(px) * gain + shift)
            yb.append(np.ascontiguousarray(pt))
        return torch.from_numpy(np.stack(xb)), torch.from_numpy(np.stack(yb)[:, None].astype(np.float32))


def collate(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


# ── inference ────────────────────────────────────────────────────────────
@torch.no_grad()
def prob_map(model, im, fov, dev, mode="rgb"):
    x = torch.from_numpy(to_input(im, fov, mode))[None].to(dev)
    _, _, h, w = x.shape
    out = torch.zeros((h, w), device=dev)
    step = TILE - 2 * MARGIN
    for y0 in range(0, max(h - 2 * MARGIN, 1), step):
        for x0 in range(0, max(w - 2 * MARGIN, 1), step):
            ya, xa = max(y0 - MARGIN, 0), max(x0 - MARGIN, 0)
            yb, xb = min(y0 + step + MARGIN, h), min(x0 + step + MARGIN, w)
            crop = x[:, :, ya:yb, xa:xb]
            ph, pw = (-crop.shape[2]) % 32, (-crop.shape[3]) % 32
            crop = F.pad(crop, (0, pw, 0, ph))
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                p = torch.sigmoid(model(crop).float())[0, 0, :yb - ya, :xb - xa]
            ye, xe = min(y0 + step, h), min(x0 + step, w)
            out[y0:ye, x0:xe] = p[y0 - ya:ye - ya, x0 - xa:xe - xa]
    out *= torch.from_numpy(fov).to(dev)
    return out


def peaks(prob):
    """Local maxima of the (3×3-smoothed) probability map → [[x, y, conf, r]]."""
    p = F.avg_pool2d(prob[None, None], 3, 1, 1)[0, 0]
    mx = F.max_pool2d(p[None, None], PEAK_WIN, 1, PEAK_WIN // 2)[0, 0]
    ys, xs = torch.nonzero((p == mx) & (p >= MIN_PROB), as_tuple=True)
    conf = p[ys, xs]
    order = torch.argsort(conf, descending=True)[:MAX_PER_IMG]
    area = (prob > 0.5).float()
    r = F.avg_pool2d(area[None, None], PEAK_WIN, 1, PEAK_WIN // 2)[0, 0] * PEAK_WIN ** 2
    rr = torch.sqrt(r[ys, xs] / math.pi).clamp(min=2.0)
    return [[float(xs[i]), float(ys[i]), round(float(conf[i]), 4), round(float(rr[i]), 1)] for i in order.tolist()]


def quick_ap(preds_by, items):
    """AP and best F1 with eval_ma.py's matching rule (greedy by score, tol = max(5 px, MA diameter))."""
    scored, n_gt = [], 0
    for it in items:
        gts = np.asarray(it["ma"], np.float64).reshape(-1, 3); n_gt += len(gts)
        used = np.zeros(len(gts), bool)
        for x, y, c, _ in sorted(preds_by[it["id"]], key=lambda p: -p[2]):
            tp = False
            if len(gts):
                d = np.hypot(gts[:, 0] - x, gts[:, 1] - y)
                ok = (d <= np.maximum(TOL_MIN, gts[:, 2])) & ~used
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmin(d[ok])]; used[j] = True; tp = True
            scored.append((c, tp))
    scored.sort(key=lambda t: -t[0])
    tps = np.cumsum([t[1] for t in scored]); k = np.arange(1, len(scored) + 1)
    prec, rec = tps / k, tps / max(n_gt, 1)
    pr = np.maximum.accumulate(prec[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * pr))
    f1 = float(np.max(2 * prec * rec / np.maximum(prec + rec, 1e-9))) if len(k) else 0.0
    return ap, f1


def predict_items(model, items, dev, mode="rgb"):
    model.eval()
    out, t = {}, 0.0
    for it in items:
        im = cv2.imread(it["img"]); fov = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 0
        t0 = time.perf_counter()
        out[it["id"]] = peaks(prob_map(model, im, fov, dev, mode))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t += time.perf_counter() - t0
    return out, t / max(len(items), 1)


# ── main ─────────────────────────────────────────────────────────────────
def train(a, items, dev):
    torch.manual_seed(0)
    tr = [i for i in items if i["split"] == "train"]
    va = [i for i in items if i["split"] == "val"]
    stats = None
    if a.input in ("rgb", "rgb01"):
        t0 = time.time()
        stats = photo_stats(tr, a.input, Path(a.norm) / "unet_stats.pkl")
        print(f"photo stats: {len(stats)} photos, {time.time() - t0:.0f} s", flush=True)
    dl = torch.utils.data.DataLoader(Patches(tr, k=a.k, reps=a.reps, mode=a.input, pos_frac=a.pos_frac, stats=stats),
                                     batch_size=a.imgs, shuffle=True,
                                     num_workers=a.workers, collate_fn=collate, drop_last=True,
                                     persistent_workers=a.workers > 0)
    model = build(a.arch, a.base, a.encoder_weights).to(dev)
    enc = [p_ for n, p_ in model.named_parameters() if n.startswith("enc.")] if a.arch == "yolov8m" else []
    ids = {id(p_) for p_ in enc}
    rest = [p_ for p_ in model.parameters() if id(p_) not in ids]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": enc, "lr": a.lr * a.enc_lr_mult}] if enc else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.epochs * len(dl), pct_start=a.warmup)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, bad, log = -1.0, 0, []
    pw = torch.tensor(a.pos_weight, device=dev)
    print(f"train photos {len(tr)}, val {len(va)}, steps/epoch {len(dl)}, patches/step {a.imgs * a.k}", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logit = model(xb)
            logit = logit.float()
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * yb).sum() + 1) / (p.sum() + yb.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pw) + dice
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        row = {"epoch": ep, "loss": tot / len(dl), "sec": round(time.time() - t0, 1)}
        if ep % a.val_every == 0 or ep == a.epochs:
            preds, _ = predict_items(model, va, dev, a.input)
            row["val_ap"], row["val_f1"] = quick_ap(preds, va)
            if row["val_ap"] > best:
                best, bad = row["val_ap"], 0
                torch.save({"model": model.state_dict(), "base": a.base, "epoch": ep, "input": a.input, "arch": a.arch}, out / "best.pt")
            else:
                bad += 1
        torch.save({"model": model.state_dict(), "base": a.base, "epoch": ep, "input": a.input, "arch": a.arch}, out / "last.pt")
        log.append(row); json.dump(log, open(out / "log.json", "w"), indent=1)
        print(json.dumps(row), flush=True)
        if bad >= a.patience:
            print(f"early stop: no val AP gain for {a.patience} checks, best {best:.4f}", flush=True)
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--norm", default="data/norm")
    ap.add_argument("--out", default="runs/ma_unet")
    ap.add_argument("--weights", default="runs/ma_unet/best.pt")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--reps", type=int, default=2, help="passes over the train photos per epoch")
    ap.add_argument("--imgs", type=int, default=2, help="photos per step")
    ap.add_argument("--k", type=int, default=8, help="patches per photo")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--input", choices=["rgb", "expert", "rgb01"], default=None,
                    help="default: rgb01 for --arch yolov8m, rgb otherwise")
    ap.add_argument("--arch", choices=["unet", "yolov8m"], default="unet")
    ap.add_argument("--encoder-weights", default="yolov8m.pt", help="COCO weights for --arch yolov8m")
    ap.add_argument("--enc-lr-mult", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-every", type=int, default=3)
    ap.add_argument("--pos-weight", type=float, default=1.0, help="BCE weight of MA pixels (they are <1 %% of a patch)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--pos-frac", type=float, default=0.5, help="share of patches centred near an MA")
    ap.add_argument("--warmup", type=float, default=0.05, help="OneCycle warm-up share of all steps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: at most N photos per split")
    a = ap.parse_args()
    if a.input is None:
        a.input = "rgb01" if a.arch == "yolov8m" else "rgb"
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    items = json.load(open(Path(a.norm) / "index.json"))
    if a.limit:
        by = {}
        for it in items:
            by.setdefault((it["ds"], it["split"]), []).append(it)
        items = [i for v in by.values() for i in v[:a.limit]]
    if a.mode == "train":
        train(a, items, dev)
        return
    ck = torch.load(a.weights, map_location=dev)
    model = build(ck.get("arch", "unet"), ck["base"]).to(dev); model.load_state_dict(ck["model"])
    sel = [i for i in items if i["split"] in a.splits]
    preds, ms = predict_items(model, sel, dev, ck.get("input", "rgb"))
    json.dump(preds, open(a.out, "w"))
    for ds in ("idrid", "ddr"):
        for sp in a.splits:
            s = [i for i in sel if i["ds"] == ds and i["split"] == sp]
            if s:
                apv, f1 = quick_ap(preds, s)
                print(f"{ds} {sp}: photos {len(s)}, AP {apv:.3f}, best F1 {f1:.3f}")
    print(f"saved {a.out}; {ms * 1000:.0f} ms/photo on {dev.type}, epoch {ck['epoch']}")


if __name__ == "__main__":
    main()
