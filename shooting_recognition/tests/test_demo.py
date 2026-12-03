"""Demo mode (/demo): photo list from DEMO_DIR and page parameters (no GPU, database or weights).

Run from shooting_recognition/:  ./venv/bin/python -m unittest discover tests
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask  # noqa: E402

import web.lab as lab  # noqa: E402


def make_app() -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "web" / "templates"),
                static_folder=str(ROOT / "web" / "static"))
    app.register_blueprint(lab.lab_bp)
    return app


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name in ("b.jpg", "a.PNG", "notes.txt", "README.md"):
            (self.dir / name).write_bytes(b"x")
        (self.dir / "sub.jpg").mkdir()
        self.patch = mock.patch.object(lab, "DEMO_DIR", self.dir)
        self.patch.start()
        self.client = make_app().test_client()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_list_only_images_sorted(self):
        data = self.client.get("/demo/list").get_json()
        self.assertEqual(data["photos"], ["a.PNG", "b.jpg"])
        self.assertEqual(data["dir"], str(self.dir))

    def test_missing_dir_gives_empty_list(self):
        with mock.patch.object(lab, "DEMO_DIR", self.dir / "nope"):
            self.assertEqual(self.client.get("/demo/list").get_json()["photos"], [])

    def test_photo_outside_list_is_404(self):
        self.assertEqual(self.client.get("/demo/photo/notes.txt").status_code, 404)
        self.assertEqual(self.client.get("/demo/photo/../config/settings.py").status_code, 404)

    def test_unreadable_photo_is_422(self):
        self.assertEqual(self.client.get("/demo/photo/b.jpg").status_code, 422)

    def test_page_clamps_parameters(self):
        html = self.client.get("/demo?interval=999&conf=7&rule=evil").get_data(as_text=True)
        self.assertIn("interval: 60.0", html)
        self.assertIn("conf: 0.95", html)
        self.assertIn('rule: "touch"', html)


if __name__ == "__main__":
    unittest.main()
