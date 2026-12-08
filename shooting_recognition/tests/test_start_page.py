"""Start page: a running session is shown with links, form errors are shown on the page (not JSON).

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
No GPU, database or weights needed.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask  # noqa: E402

from web import routes  # noqa: E402

LABELS = {"yolov8m": "YOLOv8m", "rtdetr-l": "RT-DETR-L", "fusion": "YOLOv8m + RT-DETR-L"}


def make_app() -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "web" / "templates"),
                static_folder=str(ROOT / "web" / "static"))
    app.register_blueprint(routes.bp)
    return app


class StartPageTest(unittest.TestCase):
    def setUp(self):
        self.patches = [
            mock.patch.object(routes.detectors, "create", return_value=mock.Mock(mock=True)),
            mock.patch.object(routes.detectors, "is_available", return_value=True),
            mock.patch.object(routes.detectors, "label", side_effect=LABELS.get),
            mock.patch.dict(routes._state, {"running": False, "calibration_done": False,
                                            "player_name": "Иван", "session_id": 7}),
        ]
        for p in self.patches:
            p.start()
        self.client = make_app().test_client()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_no_banner_without_session(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertNotIn("Вернуться к сессии", html)

    def test_running_session_banner_links_to_calibration_then_session(self):
        routes._state["running"] = True
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Иван", html)
        self.assertIn('href="/calibrate"', html)
        self.assertIn('action="/finish"', html)
        routes._state["calibration_done"] = True
        self.assertIn('href="/session"', self.client.get("/").get_data(as_text=True))

    def test_start_while_running_shows_page_not_json(self):
        routes._state["running"] = True
        r = self.client.post("/start", data={"player_name": "Пётр", "source_type": "usb"})
        self.assertEqual(r.status_code, 409)
        self.assertIn("text/html", r.content_type)
        html = r.get_data(as_text=True)
        self.assertIn("ещё идёт", html)
        self.assertIn("Вернуться к сессии", html)

    def test_model_choice_with_default_thresholds(self):
        html = self.client.get("/").get_data(as_text=True)
        for key, label in LABELS.items():
            self.assertIn(f'value="{key}"', html)
            self.assertIn(label, html)
        self.assertIn('data-conf="0.55"', html)       # RT-DETR-L default threshold
        self.assertRegex(html, r'value="yolov8m"[^>]*\n?[^>]*checked')

    def test_form_error_shown_on_page(self):
        r = self.client.post("/start", data={"player_name": "Пётр", "source_type": "ip", "rtsp_url": " "})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Нужен адрес RTSP", r.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
