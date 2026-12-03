"""Times from the DB are shown in the configured zone (default Europe/Moscow, UTC+3)."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.models import _iso_local  # noqa: E402


class LocalTimeTest(unittest.TestCase):
    def test_utc_to_moscow(self):
        dt = datetime(2026, 12, 3, 11, 5, 58, tzinfo=timezone.utc)
        self.assertTrue(_iso_local(dt).startswith("2026-12-03T14:05:58"))

    def test_naive_is_utc_and_none_passes(self):
        self.assertTrue(_iso_local(datetime(2026, 12, 3, 23, 30)).startswith("2026-12-04T02:30"))
        self.assertIsNone(_iso_local(None))


if __name__ == "__main__":
    unittest.main()
