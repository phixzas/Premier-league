from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests


PREMIER_LEAGUE_API = "https://footballapi.pulselive.com/football"
UK_TIMEZONE = ZoneInfo("Europe/London")
LIVE_MATCH_WINDOW = timedelta(hours=3)


def season_label(now: datetime) -> str:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    season_start = now.year if now.month >= 7 else now.year - 1
    return f"{season_start}/{season_start + 1}"


def fetch_current_season_fixtures(now: datetime) -> list[dict]:
    label = season_label(now)
    headers = {
        "origin": "https://www.premierleague.com",
        "user-agent": "Mozilla/5.0",
        "content-type": "application/x-www-form-urlencoded; charset=UTF-8",
    }
    seasons_response = requests.get(
        f"{PREMIER_LEAGUE_API}/competitions/1/compseasons",
        params={"page": 0, "pageSize": 100},
        headers=headers,
        timeout=20,
    )
    seasons_response.raise_for_status()
    season_data = seasons_response.json()
    if not isinstance(season_data, dict):
        raise ValueError("Premier League season response is not an object")
    seasons = season_data.get("content")
    if not isinstance(seasons, list):
        raise ValueError("Premier League season response is missing its content list")

    season = next(
        (
            item for item in seasons
            if isinstance(item, dict)
            and isinstance(item.get("label"), str)
            and label in item["label"]
        ),
        None,
    )
    if season is None:
        raise ValueError(f"Premier League season {label} was not found")
    try:
        season_id = int(season["id"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Premier League season {label} has an invalid ID") from error

    fixtures_response = requests.get(
        f"{PREMIER_LEAGUE_API}/fixtures",
        params={
            "comp": 1,
            "compSeasons": season_id,
            "page": 0,
            "pageSize": 500,
        },
        headers=headers,
        timeout=20,
    )
    fixtures_response.raise_for_status()
    fixture_data = fixtures_response.json()
    if not isinstance(fixture_data, dict):
        raise ValueError("Premier League fixture response is not an object")
    fixtures = fixture_data.get("content")
    if not isinstance(fixtures, list):
        raise ValueError("Premier League fixture response is missing its content list")
    return fixtures


def select_next_24h_fixtures(fixtures: list[dict], now: datetime) -> list[dict]:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    next_24h = now + timedelta(hours=24)
    matches = []
    for fixture in fixtures:
        try:
            kickoff = datetime.fromtimestamp(
                float(fixture["kickoff"]["millis"]) / 1000,
                tz=timezone.utc,
            ).astimezone(UK_TIMEZONE)
            teams = fixture["teams"]
            home = teams[0]["team"]["name"]
            away = teams[1]["team"]["name"]
            status = fixture["status"]
        except (KeyError, IndexError, TypeError, ValueError):
            continue

        if status == "U" and now <= kickoff <= next_24h:
            display_status = "SCHEDULED"
        elif status == "L" and now - LIVE_MATCH_WINDOW <= kickoff < now:
            display_status = "IN PROGRESS"
        else:
            continue

        matches.append({
            "kickoff": kickoff,
            "home_team": home,
            "away_team": away,
            "status": display_status,
        })

    return sorted(matches, key=lambda match: match["kickoff"])
