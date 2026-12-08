"""Settings plumbing: form parsing, scoring rule per scorer, Russian summaries.

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
No GPU, database or weights needed.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recognition.model import arch_name            # noqa: E402
from recognition.scorer import ShotScorer          # noqa: E402
from reporting.labels import settings_summary      # noqa: E402


# Concentric ellipses like calibration.black_ellipse produces (10 → 1).
ZONES = {"method": "black_ellipse", "zones": [
    {"score": n, "cx": 100.0, "cy": 100.0, "rx": 5.0 + 8 * (10 - n),
     "ry": 5.0 + 8 * (10 - n), "angle": 0.0} for n in range(10, 0, -1)]}


def _hole(cx, cy, r=3):
    return {"center": [cx, cy], "box": [cx - r, cy - r, cx + r, cy + r], "score": 0}


class ScorerRuleTest(unittest.TestCase):
    def _score(self, rule, hole):
        scorer = ShotScorer(rule=rule)
        scorer._zone_store.set(ZONES)
        return scorer.find_new_holes([hole])[0]["score"]

    def test_touch_rule_gives_higher_zone_on_line(self):
        hole = _hole(100 + 7, 100)   # centre in zone 9 (5 < 7 <= 13), edge at 4 touches the 10-ring
        self.assertEqual(self._score("center", hole), 9)
        self.assertEqual(self._score("touch", hole), 10)

    def test_rule_is_per_instance(self):
        self.assertEqual(ShotScorer(rule="center").rule, "center")
        self.assertEqual(ShotScorer(rule="TOUCH").rule, "touch")


class StartFormTest(unittest.TestCase):
    def setUp(self):
        from web import routes
        self.parse = routes._session_settings
        labels = {"yolov8m": "YOLOv8m", "rtdetr-l": "RT-DETR-L", "fusion": "YOLOv8m + RT-DETR-L"}
        self.patches = [   # no weights needed
            mock.patch.object(routes.detectors, "is_available", return_value=True),
            mock.patch.object(routes.detectors, "label", side_effect=labels.get),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_clamps_conf_and_rejects_unknown_rule(self):
        s = self.parse({"conf": "2", "scoring_rule": "bogus"})
        self.assertEqual(s["conf"], 0.95)
        self.assertIn(s["scoring_rule"], ("touch", "center"))
        self.assertEqual(self.parse({"conf": "abc"})["conf"] >= 0.05, True)

    def test_keeps_valid_values(self):
        s = self.parse({"conf": "0.3", "scoring_rule": "center"})
        self.assertEqual((s["model"], s["conf"], s["scoring_rule"]), ("YOLOv8m", 0.3, "center"))

    def test_model_choice_and_its_default_threshold(self):
        s = self.parse({"model": "fusion"})
        self.assertEqual((s["model_key"], s["model"]), ("fusion", "YOLOv8m + RT-DETR-L"))
        self.assertEqual(s["conf"], 0.5)
        self.assertEqual(self.parse({"model": "rtdetr-l"})["conf"], 0.55)
        self.assertEqual(self.parse({"model": "bogus"})["model_key"], "yolov8m")


class LabelsTest(unittest.TestCase):
    def test_arch_name(self):
        self.assertEqual(arch_name("yolov8m.pt"), "YOLOv8m")
        self.assertEqual(arch_name("rtdetr-l.pt"), "RT-DETR-L")
        self.assertEqual(arch_name("", fallback="X"), "X")

    def test_summary_in_russian(self):
        rows = dict(settings_summary(
            {"model": "YOLOv8m", "conf": 0.35, "scoring_rule": "touch"},
            {"method": "black_ellipse", "edited": True}))
        self.assertEqual(rows["Порог уверенности"], "0,35")
        self.assertEqual(rows["Подсчёт"], "по касанию (ISSF)")
        self.assertEqual(rows["Калибровка"], "эллипс чёрного яблока, шаблон ISSF, поправлена вручную")
        fitted = dict(settings_summary({}, {"method": "black_ellipse", "template": "fitted"}))
        self.assertEqual(fitted["Калибровка"], "эллипс чёрного яблока, кольца по линиям мишени")
        self.assertEqual(settings_summary(None), [])


if __name__ == "__main__":
    unittest.main()
