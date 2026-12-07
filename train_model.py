import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}


def poisson(rate, goals):
    return (math.exp(-rate) * (rate**goals)) / math.factorial(goals)


def get_probabilities(home_rate, away_rate):
    p0 = poisson(home_rate, 0) * poisson(away_rate, 0)
    p1 = (
        poisson(home_rate, 1) * poisson(away_rate, 0)
        + poisson(home_rate, 0) * poisson(away_rate, 1)
    )
    p2 = (
        poisson(home_rate, 2) * poisson(away_rate, 0)
        + poisson(home_rate, 1) * poisson(away_rate, 1)
        + poisson(home_rate, 0) * poisson(away_rate, 2)
    )
    over_probability = 1 - p0 - p1 - p2
    home_probability = sum(
        poisson(home_rate, home_goals) * poisson(away_rate, away_goals)
        for home_goals in range(6)
        for away_goals in range(6)
        if home_goals > away_goals
    )
    draw_probability = sum(
        poisson(home_rate, goals) * poisson(away_rate, goals)
        for goals in range(6)
    )
    away_probability = sum(
        poisson(home_rate, home_goals) * poisson(away_rate, away_goals)
        for home_goals in range(6)
        for away_goals in range(6)
        if home_goals < away_goals
    )
    total_probability = home_probability + draw_probability + away_probability
    home_probability /= total_probability
    draw_probability /= total_probability
    away_probability /= total_probability

    best_score = max(
        ((home_goals, away_goals) for home_goals in range(5) for away_goals in range(5)),
        key=lambda score: poisson(home_rate, score[0]) * poisson(away_rate, score[1]),
    )
    return (
        over_probability,
        home_probability,
        draw_probability,
        away_probability,
        f"{best_score[0]}-{best_score[1]}",
    )


def train(data_dir, output_dir):
    data_files = sorted(data_dir.glob("*.csv"))
    if not data_files:
        raise ValueError(f"No season CSV files found in {data_dir}")

    seasons = []
    for season_number, data_file in enumerate(data_files):
        season = pd.read_csv(data_file)
        missing_columns = REQUIRED_COLUMNS - set(season.columns)
        if missing_columns:
            raise ValueError(
                f"{data_file} is missing required columns: {', '.join(sorted(missing_columns))}"
            )
        season = season.copy()
        season["Season"] = season_number
        seasons.append(season)

    df = pd.concat(seasons, ignore_index=True)
    df = df[["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].dropna()
    if df.empty:
        raise ValueError(f"No completed matches found in {data_dir}")

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="raise")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="raise")
    df = df.sort_values(["Season", "Date"]).reset_index(drop=True)
    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["Over25"] = (df["TotalGoals"] > 2.5).astype(int)
    df["Result"] = np.where(
        df["FTHG"] > df["FTAG"],
        "H",
        np.where(df["FTHG"] == df["FTAG"], "D", "A"),
    )
    df["CorrectScore_Cap"] = (
        df["FTHG"].clip(upper=4).astype(str)
        + "-"
        + df["FTAG"].clip(upper=4).astype(str)
    )

    last_100 = df.tail(100)
    league_home_avg = last_100["FTHG"].mean()
    league_away_avg = last_100["FTAG"].mean()
    if league_home_avg <= 0 or league_away_avg <= 0:
        raise ValueError("Completed matches must have positive average goals for both teams")

    attack = {}
    defence = {}
    df["Poisson_Home"] = 0.0
    df["Poisson_Away"] = 0.0
    df["Poisson_Over_Prob"] = 0.0
    df["Pred_H"] = 0.0
    df["Pred_D"] = 0.0
    df["Pred_A"] = 0.0
    df["Pred_CS"] = "0-0"

    for _, group in df.groupby("Season"):
        for idx in group.index:
            row = df.loc[idx]
            home_team, away_team = row["HomeTeam"], row["AwayTeam"]
            if home_team not in attack:
                attack[home_team] = [league_home_avg]
                defence[home_team] = [league_away_avg]
            if away_team not in attack:
                attack[away_team] = [league_away_avg]
                defence[away_team] = [league_home_avg]

            home_rate = (
                np.mean(attack[home_team][-10:])
                / league_home_avg
                * np.mean(defence[away_team][-10:])
                / league_away_avg
                * league_home_avg
            )
            away_rate = (
                np.mean(attack[away_team][-10:])
                / league_away_avg
                * np.mean(defence[home_team][-10:])
                / league_home_avg
                * league_away_avg
            )
            home_rate = max(0.3, min(3.0, 0.8 * home_rate + 0.2 * league_home_avg))
            away_rate = max(0.2, min(2.6, 0.8 * away_rate + 0.2 * league_away_avg))

            over_prob, home_prob, draw_prob, away_prob, best_score = get_probabilities(
                home_rate, away_rate
            )
            df.at[idx, "Poisson_Home"] = home_rate
            df.at[idx, "Poisson_Away"] = away_rate
            df.at[idx, "Poisson_Over_Prob"] = over_prob
            df.at[idx, "Pred_H"] = home_prob
            df.at[idx, "Pred_D"] = draw_prob
            df.at[idx, "Pred_A"] = away_prob
            df.at[idx, "Pred_CS"] = best_score

            attack[home_team].append(row["FTHG"])
            defence[home_team].append(row["FTAG"])
            attack[away_team].append(row["FTAG"])
            defence[away_team].append(row["FTHG"])

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "attack.pkl").open("wb") as model_file:
        pickle.dump(attack, model_file)
    with (output_dir / "defence.pkl").open("wb") as model_file:
        pickle.dump(defence, model_file)
    with (output_dir / "league_avg.pkl").open("wb") as model_file:
        pickle.dump(
            {"home_avg": league_home_avg, "away_avg": league_away_avg},
            model_file,
        )
    df.to_csv(output_dir / "processed_history.csv", index=False)
    print(
        f"Trained on {len(df)} completed matches across {len(data_files)} seasons. "
        f"League averages: home {league_home_avg:.2f}, away {league_away_avg:.2f}."
    )


def main():
    parser = argparse.ArgumentParser(description="Train the Premier League predictor.")
    project_dir = Path(__file__).resolve().parent
    parser.add_argument("--data-dir", type=Path, default=project_dir / "Data")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "Notebook")
    args = parser.parse_args()
    train(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
