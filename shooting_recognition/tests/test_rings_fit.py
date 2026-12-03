"""Ring layout read from the printed lines (calibration.black_ellipse.fit_rings) on synthetic targets.

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibration.black_ellipse import DEFAULT_TEMPLATE, TEMPLATES, detect_by_bull  # noqa: E402


def draw_target(radii, bull_zone, size=900, squash=1.0, label_digits=True):
    """White sheet with ring lines at radii {zone: px}, black bull = zones bull_zone..10."""
    img = np.full((size, size, 3), 235, np.uint8)
    c = (size // 2, size // 2)

    def ell(r, color, th):
        cv2.ellipse(img, c, (int(r), int(r * squash)), 0, 0, 360, color, th, cv2.LINE_AA)

    ell(radii[bull_zone], (20, 20, 20), -1)
    for n, r in radii.items():
        ell(r, (235, 235, 235) if n > bull_zone else (40, 40, 40), 2)
    if label_digits:
        for n, r in radii.items():
            inner = radii.get(n + 1, 0)
            x = int(c[0] + (r + inner) / 2) - 8
            cv2.putText(img, str(n), (x, c[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (235, 235, 235) if n >= bull_zone else (40, 40, 40), 2)
    return img


def zone_radii(calib):
    return {z["score"]: max(z["rx"], z["ry"]) for z in calib["zones"]}


class RingsFitTest(unittest.TestCase):
    def assertRadii(self, got, want, tol=0.04):
        self.assertEqual(sorted(got), sorted(want))
        for n, r in want.items():
            self.assertAlmostEqual(got[n], r, delta=max(tol * r, 1.5), msg=f"zone {n}: {got[n]} vs {r}")

    def test_issf_target_keeps_template(self):
        bull = 120
        radii = {n: bull * k for n, k in TEMPLATES[DEFAULT_TEMPLATE].items()}
        calib = detect_by_bull(draw_target(radii, 7, size=1000))
        self.assertEqual(calib["template"], DEFAULT_TEMPLATE)
        self.assertRadii(zone_radii(calib), radii, tol=0.02)

    def test_bull_is_zones_9_10_with_wide_rings(self):
        bull, step = 50, 0.62
        radii = {10: bull * 0.43, 9: bull}
        radii.update({n: bull * (1 + (9 - n) * step) for n in range(8, 0, -1)})
        calib = detect_by_bull(draw_target(radii, 9))
        self.assertEqual(calib["template"], "fitted")
        self.assertEqual(calib["bull_zone"], 9)
        self.assertRadii(zone_radii(calib), radii)

    def test_bull_is_ten_and_only_rings_6_to_10(self):
        bull, step = 45, 1.33
        radii = {10: bull}
        radii.update({n: bull * (1 + (10 - n) * step) for n in range(9, 5, -1)})
        calib = detect_by_bull(draw_target(radii, 10, squash=0.93))
        self.assertEqual(calib["template"], "fitted")
        self.assertEqual(calib["bull_zone"], 10)
        self.assertRadii(zone_radii(calib), radii)

    def test_steep_view_keeps_issf_template(self):
        bull, step = 50, 0.62
        radii = {10: bull * 0.43, 9: bull}
        radii.update({n: bull * (1 + (9 - n) * step) for n in range(8, 0, -1)})
        calib = detect_by_bull(draw_target(radii, 9, squash=0.7))
        self.assertEqual(calib["template"], DEFAULT_TEMPLATE)

    def test_uniform_rings_bull_7_to_10(self):
        bull, step = 100, 0.31
        radii = {n: bull * (1 + (7 - n) * step) for n in range(10, 0, -1)}
        calib = detect_by_bull(draw_target(radii, 7))
        self.assertEqual(calib["template"], "fitted")
        self.assertEqual(calib["bull_zone"], 7)
        self.assertRadii(zone_radii(calib), radii)


if __name__ == "__main__":
    unittest.main()
