"""«Проверка фото»: YOLO label parsing and hole matching (no GPU, database or weights).

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web.lab import _parse_labels, _score_holes, match_holes  # noqa: E402

ZONES = [{"score": n, "cx": 100.0, "cy": 100.0, "rx": 5.0 + 8 * (10 - n),
          "ry": 5.0 + 8 * (10 - n), "angle": 0.0} for n in range(10, 0, -1)]


class ParseLabelsTest(unittest.TestCase):
    def test_holes_kept_targets_dropped(self):
        text = "3 0.5 0.5 0.02 0.03\n11 0.5 0.5 0.9 0.9\n12 0.5 0.5 0.3 0.3\n\nbad line\n"
        boxes = _parse_labels(text, 1000, 500)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]
        self.assertAlmostEqual(x1, 490); self.assertAlmostEqual(x2, 510)
        self.assertAlmostEqual(y1, 242.5); self.assertAlmostEqual(y2, 257.5)


class MatchHolesTest(unittest.TestCase):
    def test_greedy_one_to_one(self):
        dets = [{"box": [98, 98, 106, 106]}, {"box": [99, 99, 105, 105]}, {"box": [300, 300, 306, 306]}]
        gt = [[97, 97, 105, 105]]
        self.assertEqual(match_holes(dets, gt), [0, None, None])


class ScoreHolesTest(unittest.TestCase):
    def test_touch_beats_center_on_line(self):
        # centre at distance 14 (zone 9 ends at 13), radius 3 → touches zone 9 line
        holes = [{"box": [111, 97, 117, 103], "center": [114, 100], "confidence": 0.9}]
        s = _score_holes(holes, ZONES)[0]
        self.assertEqual((s["center"], s["touch"]), (8, 9))
        self.assertEqual(_score_holes(holes, [])[0]["touch"], 0)


if __name__ == "__main__":
    unittest.main()
