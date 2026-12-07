import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from train_model import train


class ModelTrainingTests(unittest.TestCase):
    def test_trains_from_completed_matches_and_writes_predictor_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "Data"
            output_dir = root / "Notebook"
            data_dir.mkdir()
            pd.DataFrame(
                [
                    ("01/08/2026", "Arsenal", "Chelsea", 2, 1),
                    ("08/08/2026", "Chelsea", "Arsenal", 0, 0),
                    ("15/08/2026", "Arsenal", "Chelsea", None, None),
                ],
                columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"],
            ).to_csv(data_dir / "2627.csv", index=False)

            train(data_dir, output_dir)

            with (output_dir / "attack.pkl").open("rb") as model_file:
                attack = pickle.load(model_file)
            with (output_dir / "defence.pkl").open("rb") as model_file:
                defence = pickle.load(model_file)
            with (output_dir / "league_avg.pkl").open("rb") as model_file:
                league = pickle.load(model_file)
            processed = pd.read_csv(output_dir / "processed_history.csv")

            self.assertEqual(set(attack), {"Arsenal", "Chelsea"})
            self.assertEqual(set(defence), {"Arsenal", "Chelsea"})
            self.assertEqual(league, {"home_avg": 1.0, "away_avg": 0.5})
            self.assertEqual(len(processed), 2)
            self.assertTrue(
                {"Poisson_Home", "Poisson_Away", "Pred_H", "Pred_D", "Pred_A"}
                .issubset(processed.columns)
            )

    def test_fails_when_no_completed_matches_are_available(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "Data"
            data_dir.mkdir()
            pd.DataFrame(
                [("01/08/2026", "Arsenal", "Chelsea", None, None)],
                columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"],
            ).to_csv(data_dir / "2627.csv", index=False)

            with self.assertRaisesRegex(ValueError, "No completed matches"):
                train(data_dir, root / "Notebook")


if __name__ == "__main__":
    unittest.main()
