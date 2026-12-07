# EPL Match Predictor

Context-aware ML model for Premier League: Over/Under 2.5 + 1X2 + Correct Score (90 mins only).

## Features
- Form Last 5 (Goals, Points)
- xG Form (Expected Goals from Shots + Shots on Target + Corners)
- Rest Days + Rest Advantage
- Stakes: Matchweek, Season Progress, Points, Position, Title Race, Relegation Battle, Must Win, Dead Rubber
- H2H Over Rate Last 5
- Derby, Top6 Clash, Winter, Weekend
- Weather (Open-Meteo) - Live adjustment
- Correct Score: Poisson + Direct Classifier

## No Lineup
Lineup comes 1 hour before kickoff, too late. Model uses form + xG which already capture missing players effect.

## Auto Retrain
GitHub Actions downloads the latest season results, retrains the model, and
commits the updated dataset and model artifacts every Monday at 6:00 PM
Lagos time (17:00 UTC). The workflow can also be started manually from the
repository's Actions tab. Scheduled workflows require Actions to be enabled and
the default branch to contain `.github/workflows/retrain.yml`.

The app's **Retrain Now** button starts that same GitHub Actions workflow. To
enable it on Streamlit Community Cloud, add a fine-grained GitHub token as
`GITHUB_TOKEN` in the app's Secrets settings. Limit the token to this repository
with **Actions: Read and write** permission; do not put the token in source code.
The workflow itself uses its own `contents: write` permission to commit trained
artifacts.

## Fixtures
The Streamlit Predict tab fetches the current Premier League season schedule
and shows scheduled or in-progress matches in the next 24 hours, using UK local
time. If the fixture service cannot be reached, the app reports the error
rather than presenting an empty schedule as fact.

## Run
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the FastAPI service used by the FORMLY website:

```bash
python -m uvicorn api:app --reload
```

The API and interactive API docs are at `http://localhost:8000` and
`http://localhost:8000/docs`. Set `FORMLY_API_URL` to the website URL before
starting the API. Team and prediction endpoints require an
`Authorization: Bearer <token>` header with a valid token and active Football
subscription.

### API endpoints

- `GET /health` checks that the API is running.
- `GET /teams` lists teams supported by the model.
- `POST /predict` predicts a match. Send JSON such as:

```json
{
  "home_team": "Arsenal",
  "away_team": "Chelsea"
}
```

Predictions include expected goals, 1X2 and Over/Under 2.5 probabilities,
and the most likely score. Unknown teams return `404`.
