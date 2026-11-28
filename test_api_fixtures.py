import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from api import LIVE_MATCH_WINDOW, _fixture_status


class FixtureStatusTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 28, 16, 0, tzinfo=ZoneInfo("Europe/London"))
        self.next_24h = self.now + timedelta(hours=24)

    def test_in_progress_fixture_is_included(self):
        kickoff = self.now - timedelta(hours=2)

        self.assertEqual(
            _fixture_status(kickoff, self.now, self.next_24h, None),
            "IN PROGRESS",
        )

    def test_finished_fixture_is_excluded(self):
        kickoff = self.now - timedelta(hours=2)

        self.assertIsNone(
            _fixture_status(kickoff, self.now, self.next_24h, "H"),
        )

    def test_scheduled_fixture_within_next_24_hours_is_included(self):
        kickoff = self.now + timedelta(hours=23)

        self.assertEqual(
            _fixture_status(kickoff, self.now, self.next_24h, None),
            "SCHEDULED",
        )

    def test_fixture_outside_schedule_and_live_windows_is_excluded(self):
        kickoff = self.now - LIVE_MATCH_WINDOW - timedelta(minutes=1)

        self.assertIsNone(
            _fixture_status(kickoff, self.now, self.next_24h, None),
        )


if __name__ == "__main__":
    unittest.main()
