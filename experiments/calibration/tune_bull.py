"""Подбор порогов поиска яблока (calibration/black_ellipse.py) на valid-частях; test не используется.

    ../../.venv-exp/bin/python tune_bull.py
"""
import itertools
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shooting_recognition"))
import calibration.black_ellipse as BE  # noqa: E402
from calibration.auto_detect import detect_target, get_score_from_zones  # noqa: E402
from eval_calibration import load_dataset, touch_point  # noqa: E402

SETS = {
    "KNSA valid": ("~/Documents/9. CODE/KNSA-shooting-target", "valid"),
    "BAT valid": ("~/Documents/9. CODE/Project-BAT-v30", "valid"),
}
data = {}
for name, (d, split) in SETS.items():
    data[name] = [(cv2.imread(i["path"]), i["holes"]) for i in load_dataset(Path(os.path.expanduser(d)))
                  if i["split"] == split]

grid = list(itertools.product([0.85, 0.7, 0.5], [0.004, 0.0015], [0.3, 0.2]))
print(f"{'shape':>6}{'area':>8}{'axes':>6}" + "".join(f"{n:>22}" for n in SETS))
for shp, area, axes in grid:
    BE._MIN_SHAPE, BE._MIN_AREA, BE._MIN_AXIS_RATIO = shp, area, axes
    cells = []
    for name, items in data.items():
        ok = n = rings = 0
        for img, holes in items:
            H, W = img.shape[:2]
            d = detect_target(img)
            rings += d["method"] == "rings"
            for s, xc, yc, w, h in holes:
                p = get_score_from_zones(*touch_point(xc * W, yc * H, 0.25 * (w * W + h * H), d["zones"]), d["zones"])
                ok += p == s; n += 1
        cells.append(f"{ok / n:>8.1%} (запасной {rings:>3})")
    print(f"{shp:>6}{area:>8}{axes:>6}" + "".join(f"{c:>22}" for c in cells))
