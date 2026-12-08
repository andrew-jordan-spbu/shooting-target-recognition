"""Fusion of two detectors (recognition/fusion.py), the model registry and the lab fusion.

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
No GPU, database or weights needed.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recognition import detectors                                   # noqa: E402
from recognition.fusion import fuse_detections, pair_detections     # noqa: E402


def det(cx, cy, conf, r=5):
    return {"score": 0, "class": "hole", "confidence": conf,
            "box": [cx - r, cy - r, cx + r, cy + r], "center": [cx, cy]}


class FuseTest(unittest.TestCase):
    def test_pair_and_solo(self):
        a = [det(100, 100, 0.8), det(300, 300, 0.6)]
        b = [det(102, 101, 0.6), det(500, 500, 0.9)]
        holes = fuse_detections(a, b)
        self.assertEqual(len(holes), 3)
        both = holes[0]
        self.assertEqual(both["found_by"], 2)
        self.assertAlmostEqual(both["confidence"], 0.7)
        self.assertEqual(both["center"], [101.0, 100.0])   # conf-weighted, rounded box
        solo = {round(h["confidence"], 2) for h in holes[1:]}
        self.assertEqual(solo, {0.3, 0.45})               # one model → half of its confidence

    def test_strongest_pair_wins_over_nearest_duplicate(self):
        # RT-DETR keeps a weak duplicate right on the YOLO box and the real detection a bit off
        a = [det(100, 100, 0.7)]
        b = [det(100, 100, 0.06), det(103, 100, 0.9)]
        self.assertIn((0, 1), pair_detections(a, b))
        self.assertAlmostEqual(fuse_detections(a, b)[0]["confidence"], 0.8)

    def test_far_boxes_do_not_pair(self):
        self.assertEqual(sorted(pair_detections([det(0, 0, 0.5)], [det(20, 0, 0.5)]), key=str),
                         sorted([(0, None), (None, 0)], key=str))

    def test_threshold_and_order(self):
        a = [det(10, 10, 0.4), det(100, 100, 0.9)]
        holes = fuse_detections(a, [], conf=0.3)
        self.assertEqual([h["confidence"] for h in holes], [0.45])
        self.assertEqual(fuse_detections([], []), [])


class FakeModel:
    calls = 0

    def __init__(self, path, conf=None):
        self.path, self.conf, self.mock = Path(path), conf, False

    def detect(self, frame, conf=None):
        FakeModel.calls += 1
        x = 100 if "rtdetr" not in self.path.name else 102
        return [det(x, 100, 0.8), det(400 if x == 100 else 600, 400, 0.4)]


class RegistryTest(unittest.TestCase):
    def test_resolve_key_falls_back(self):
        with mock.patch.object(detectors, "is_available", side_effect=lambda k: k == "yolov8m"):
            self.assertEqual(detectors.resolve_key("fusion"), "yolov8m")
            self.assertEqual(detectors.resolve_key(None), "yolov8m")
        with mock.patch.object(detectors, "is_available", return_value=True):
            self.assertEqual(detectors.resolve_key("fusion"), "fusion")
            self.assertEqual(detectors.resolve_key("nope"), detectors.DEFAULT_MODEL)

    def test_fusion_model_runs_parts_low_and_filters(self):
        with mock.patch.object(detectors, "is_available", return_value=True), \
                mock.patch.object(detectors, "TargetModel", FakeModel):
            m = detectors.create("fusion", conf=0.3)
            self.assertIsInstance(m, detectors.FusionModel)
            self.assertEqual([p.conf for p in m.parts], [detectors.FUSION_PART_CONF] * 2)
            holes = m.detect(np.zeros((10, 10, 3), np.uint8))
            self.assertEqual([h["found_by"] for h in holes], [2])   # solo 0.4 → 0.2 < 0.3
            single = detectors.create("rtdetr-l")
            self.assertEqual(single.conf, detectors.default_conf("rtdetr-l"))


class LabFusionTest(unittest.TestCase):
    def test_fusion_reuses_part_outputs(self):
        from web import lab
        with mock.patch.object(lab, "TargetModel", FakeModel), \
                mock.patch.object(lab, "detect_target", return_value=None), \
                mock.patch.object(lab.detectors, "label", side_effect=str):
            FakeModel.calls = 0
            res = lab.analyze_photo(np.zeros((50, 50, 3), np.uint8), ["yolov8m", "rtdetr-l", "fusion"])
        self.assertEqual(FakeModel.calls, 2)                 # fusion did not run the models again
        fused = res["models"]["fusion"]
        self.assertEqual(len(fused["holes"]), 3)            # 1 pair + 2 solo
        self.assertEqual(fused["conf"], detectors.default_conf("fusion"))
        self.assertGreaterEqual(fused["ms"], 0)


if __name__ == "__main__":
    unittest.main()
