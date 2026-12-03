"""BAT v30 → one-class hole dataset for YOLO (same remap as model_training/config.yaml):
score classes '0'…'10' → 0 (bulletholes); Target and black_contour are dropped.

Usage:  python make_bat_holes.py --src "~/Documents/9. CODE/Project-BAT-v30" --out ~/datasets/bat_holes
"""
import argparse
import os
import shutil
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(os.path.expanduser(a.src)), Path(os.path.expanduser(a.out))
    names = yaml.safe_load(open(src / "data.yaml"))["names"]
    keep = {i for i, n in enumerate(names) if n.isdigit()}
    for split in ("train", "valid", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for img in sorted((src / split / "images").iterdir()):
            shutil.copy2(img, out / split / "images" / img.name)
            lab = src / split / "labels" / (img.stem + ".txt")
            lines = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    p = line.split()
                    if len(p) == 5 and int(p[0]) in keep:
                        lines.append("0 " + " ".join(p[1:]))
            (out / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
        print(f"{split:5s} фото {n_img:5d}, пробоин {n_box:6d}")
    (out / "data.yaml").write_text("path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                                   "names:\n  0: bulletholes\n")


if __name__ == "__main__":
    main()
