"""Scale every photo to FOV radius R_NORM, crop to the FOV box, save JPEG + MA list in the new frame.

All methods (CHT, DoH + boosting, YOLO) then work on the same normalised images.
IDRiD has no validation split: the last N_VAL training photos (by name) become "val".

Usage:  python make_norm.py --index data/ma_index.json --out data/norm
"""
import argparse
import json
import math
from pathlib import Path

import cv2

from ma_classic import normalise

N_VAL_IDRID = 10
MIN_D = 3.0          # px after scaling: smaller components are treated as noise of the mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/ma_index.json")
    ap.add_argument("--out", default="data/norm")
    a = ap.parse_args()
    items = json.load(open(a.index))
    idr_train = sorted(i["id"] for i in items if i["ds"] == "idrid" and i["split"] == "train")
    to_val = set(idr_train[-N_VAL_IDRID:])
    out = []
    for n, it in enumerate(items, 1):
        split = "val" if it["id"] in to_val else it["split"]
        img = cv2.imread(it["img"])
        im, mask, k, (ox, oy) = normalise(img, it["fov"])
        stem = Path(it["img"]).stem
        dst = Path(a.out) / it["ds"] / split / f"{stem}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(dst.with_suffix(".mask.png")), mask.astype("uint8") * 255)
        ma = []
        for x, y, bw, bh, area in it["ma"]:
            d = max(math.sqrt(4 * area / math.pi), 0.5 * (bw + bh) * 0.8) * k
            if d < MIN_D * 0.5:
                continue
            ma.append([round(x * k - ox, 1), round(y * k - oy, 1), round(max(d, MIN_D), 1)])
        out.append({"id": it["id"], "ds": it["ds"], "split": split, "img": str(dst),
                    "mask": str(dst.with_suffix(".mask.png")), "k": k, "size": [im.shape[1], im.shape[0]],
                    "ma": ma})
        if n % 50 == 0:
            print(f"{n}/{len(items)}", flush=True)
    json.dump(out, open(Path(a.out) / "index.json", "w"))
    for ds in ("idrid", "ddr"):
        for sp in ("train", "val", "test"):
            sel = [o for o in out if o["ds"] == ds and o["split"] == sp]
            if sel:
                print(f"{ds:5s} {sp:5s} снимков {len(sel):4d}, МА {sum(len(o['ma']) for o in sel):6d}")


if __name__ == "__main__":
    main()
