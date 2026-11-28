import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from fixtures import season_label, select_next_24h_fixtures


class FixtureSelectionTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 28, 17, 0, tzinfo=ZoneInfo("Europe/London"))

    @staticmethod
    def fixture(kickoff, status="U", home="Arsenal", away="Chelsea"):
        return {
            "kickoff": {"millis": kickoff.timestamp() * 1000},
            "status": status,
            "teams": [
                {"team": {"name": home}},
                {"team": {"name": away}},
            ],
        }

    def test_selects_scheduled_and_live_games_but_not_completed_or_old_games(self):
        fixtures = [
            self.fixture(self.now + timedelta(hours=2)),
            self.fixture(self.now - timedelta(minutes=30), status="L"),
            self.fixture(self.now - timedelta(minutes=30), status="C"),
            self.fixture(self.now - timedelta(hours=4), status="L"),
            self.fixture(self.now + timedelta(hours=25)),
        ]

        selected = select_next_24h_fixtures(fixtures, self.now)

        self.assertEqual([item["status"] for item in selected], ["IN PROGRESS", "SCHEDULED"])

    def test_uses_the_current_football_season_across_july_boundary(self):
        self.assertEqual(season_label(self.now), "2026/2027")
        self.assertEqual(
            season_label(datetime(2027, 2, 1, tzinfo=ZoneInfo("Europe/London"))),
            "2026/2027",
        )
        self.assertEqual(
            season_label(datetime(2027, 7, 1, tzinfo=ZoneInfo("Europe/London"))),
            "2027/2028",
        )

    def test_requires_timezone_aware_now(self):
        with self.assertRaises(ValueError):
            season_label(datetime(2026, 11, 28))


if __name__ == "__main__":
    unittest.main()
