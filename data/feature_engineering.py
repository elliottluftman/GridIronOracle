"""Feature engineering pipeline for GridIron Oracle."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROLLING_WINDOW = 5
K_FACTOR = 20
ELO_HOME_ADV = 55

BASE_FEATURES = [
    "avg_points_scored",
    "avg_total_yards",
    "avg_passing_yards",
    "avg_rushing_yards",
    "avg_third_down_pct",
    "avg_redzone_pct",
    "avg_first_downs",
    "avg_time_of_possession",
    "avg_points_allowed",
    "avg_yards_allowed",
    "avg_turnovers_forced",
    "avg_sacks_made",
    "home_flag",
    "win_streak",
    "days_rest",
    "win_pct_last_5",
    "season_win_pct",
    "sos",
    "elo_rating",
]

DEFAULT_FEATURES = {
    "avg_points_scored": 22.0,
    "avg_total_yards": 345.0,
    "avg_passing_yards": 220.0,
    "avg_rushing_yards": 125.0,
    "avg_third_down_pct": 0.39,
    "avg_redzone_pct": 0.56,
    "avg_first_downs": 20.0,
    "avg_time_of_possession": 30.0,
    "avg_points_allowed": 22.0,
    "avg_yards_allowed": 345.0,
    "avg_turnovers_forced": 1.3,
    "avg_sacks_made": 2.2,
    "home_flag": 0.0,
    "win_streak": 0.0,
    "days_rest": 7.0,
    "win_pct_last_5": 0.5,
    "season_win_pct": 0.5,
    "sos": 0.5,
    "elo_rating": 1500.0,
}


@dataclass
class TeamState:
    """Rolling per-team state used to build leakage-free features."""

    history: List[dict] = field(default_factory=list)
    results: List[int] = field(default_factory=list)
    recent_opponents: List[str] = field(default_factory=list)
    streak: int = 0
    last_game_date: pd.Timestamp | None = None
    season_wins: int = 0
    season_games: int = 0


def safe_mean(values: List[float], default: float) -> float:
    """Return mean or default for empty sequence."""
    return float(np.mean(values)) if values else float(default)


def clamp_rest_days(day_delta: int | None) -> int:
    """Bucket rest to NFL-like values used by the model."""
    if day_delta is None:
        return 7
    if day_delta <= 8:
        return 7
    if day_delta <= 12:
        return 10
    return 14


def elo_expected(home_elo: float, away_elo: float) -> float:
    """Expected score for home team in Elo system."""
    return 1.0 / (1.0 + (10.0 ** ((away_elo - (home_elo + ELO_HOME_ADV)) / 400.0)))


def load_teams(root: Path) -> List[str]:
    """Load team abbreviations from metadata."""
    with (root / "web" / "static" / "teams.json").open("r", encoding="utf-8") as f:
        teams = json.load(f)
    return sorted([team["abbreviation"] for team in teams])


def compute_pre_game_features(
    team: str,
    is_home: bool,
    game_date: pd.Timestamp,
    states: Dict[str, TeamState],
    team_elos: Dict[str, float],
    opponent_win_pct_lookup: Dict[str, float],
) -> Dict[str, float]:
    """Compute rolling and situational features before a game."""
    state = states[team]
    recent = state.history[-ROLLING_WINDOW:]

    days_rest_raw = None
    if state.last_game_date is not None:
        days_rest_raw = int((game_date - state.last_game_date).days)

    recent_opponent_pcts = [opponent_win_pct_lookup.get(opp, 0.5) for opp in state.recent_opponents[-ROLLING_WINDOW:]]

    features = {
        "avg_points_scored": safe_mean([g["points_scored"] for g in recent], DEFAULT_FEATURES["avg_points_scored"]),
        "avg_total_yards": safe_mean([g["total_yards"] for g in recent], DEFAULT_FEATURES["avg_total_yards"]),
        "avg_passing_yards": safe_mean([g["passing_yards"] for g in recent], DEFAULT_FEATURES["avg_passing_yards"]),
        "avg_rushing_yards": safe_mean([g["rushing_yards"] for g in recent], DEFAULT_FEATURES["avg_rushing_yards"]),
        "avg_third_down_pct": safe_mean([g["third_down_pct"] for g in recent], DEFAULT_FEATURES["avg_third_down_pct"]),
        "avg_redzone_pct": safe_mean([g["redzone_pct"] for g in recent], DEFAULT_FEATURES["avg_redzone_pct"]),
        "avg_first_downs": safe_mean([g["first_downs"] for g in recent], DEFAULT_FEATURES["avg_first_downs"]),
        "avg_time_of_possession": safe_mean(
            [g["time_of_possession"] for g in recent], DEFAULT_FEATURES["avg_time_of_possession"]
        ),
        "avg_points_allowed": safe_mean([g["points_allowed"] for g in recent], DEFAULT_FEATURES["avg_points_allowed"]),
        "avg_yards_allowed": safe_mean([g["yards_allowed"] for g in recent], DEFAULT_FEATURES["avg_yards_allowed"]),
        "avg_turnovers_forced": safe_mean(
            [g["turnovers_forced"] for g in recent], DEFAULT_FEATURES["avg_turnovers_forced"]
        ),
        "avg_sacks_made": safe_mean([g["sacks_made"] for g in recent], DEFAULT_FEATURES["avg_sacks_made"]),
        "home_flag": 1.0 if is_home else 0.0,
        "win_streak": float(state.streak),
        "days_rest": float(clamp_rest_days(days_rest_raw)),
        "win_pct_last_5": safe_mean(state.results[-ROLLING_WINDOW:], DEFAULT_FEATURES["win_pct_last_5"]),
        "season_win_pct": float(state.season_wins / state.season_games) if state.season_games > 0 else 0.5,
        "sos": safe_mean(recent_opponent_pcts, DEFAULT_FEATURES["sos"]),
        "elo_rating": float(team_elos[team]),
    }

    return features


def update_team_state(
    team: str,
    opponent: str,
    game_date: pd.Timestamp,
    scored: int,
    allowed: int,
    yards_allowed: int,
    total_yards: int,
    passing_yards: int,
    rushing_yards: int,
    turnovers_forced: int,
    sacks_made: int,
    third_down_conversions: int,
    third_down_attempts: int,
    red_zone_scores: int,
    red_zone_attempts: int,
    time_of_possession: float,
    first_downs: int,
    states: Dict[str, TeamState],
) -> None:
    """Apply post-game updates to team state."""
    state = states[team]
    win = int(scored > allowed)

    third_down_pct = third_down_conversions / third_down_attempts if third_down_attempts else 0.0
    redzone_pct = red_zone_scores / red_zone_attempts if red_zone_attempts else 0.0

    state.history.append(
        {
            "points_scored": float(scored),
            "points_allowed": float(allowed),
            "yards_allowed": float(yards_allowed),
            "total_yards": float(total_yards),
            "passing_yards": float(passing_yards),
            "rushing_yards": float(rushing_yards),
            "turnovers_forced": float(turnovers_forced),
            "sacks_made": float(sacks_made),
            "third_down_pct": float(third_down_pct),
            "redzone_pct": float(redzone_pct),
            "time_of_possession": float(time_of_possession),
            "first_downs": float(first_downs),
            "opponent": opponent,
        }
    )
    state.recent_opponents.append(opponent)
    state.results.append(win)

    if win:
        state.streak = state.streak + 1 if state.streak >= 0 else 1
        state.season_wins += 1
    else:
        state.streak = state.streak - 1 if state.streak <= 0 else -1

    state.season_games += 1
    state.last_game_date = game_date


def build_head_to_head(raw_df: pd.DataFrame, teams: List[str]) -> dict:
    """Create head-to-head records for every team pair."""
    h2h = {
        f"{a}_{b}": {"teams": [a, b], "wins": {a: 0, b: 0}, "history": []}
        for a, b in combinations(teams, 2)
    }

    for game in raw_df.itertuples(index=False):
        team_a, team_b = sorted([game.home_team, game.away_team])
        key = f"{team_a}_{team_b}"
        winner = game.home_team if game.home_score > game.away_score else game.away_team
        h2h[key]["wins"][winner] += 1
        h2h[key]["history"].append(winner)

    output = {}
    for key, record in h2h.items():
        output[key] = {
            "teams": record["teams"],
            "wins": record["wins"],
            "last_5": record["history"][-5:],
            "games_played": len(record["history"]),
        }
    return output


def main() -> None:
    """Run the full feature engineering pipeline."""
    root = Path(__file__).resolve().parents[1]
    raw_path = root / "data" / "raw" / "nfl_games_raw.csv"
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path)
    raw_df["game_date"] = pd.to_datetime(raw_df["game_date"])
    raw_df = raw_df.sort_values(["season", "week", "game_date", "home_team", "away_team"]).reset_index(drop=True)

    teams = load_teams(root)
    states = {team: TeamState() for team in teams}
    team_elos = {team: 1500.0 for team in teams}

    current_season = None
    rows = []

    for game in raw_df.itertuples(index=False):
        if current_season is None or game.season != current_season:
            if current_season is not None:
                for team in teams:
                    team_elos[team] = 1500.0 + 0.60 * (team_elos[team] - 1500.0)
            for team in teams:
                states[team].season_wins = 0
                states[team].season_games = 0
                states[team].streak = 0
            current_season = game.season

        opponent_win_pct_lookup = {
            team: (states[team].season_wins / states[team].season_games) if states[team].season_games > 0 else 0.5
            for team in teams
        }

        home_features = compute_pre_game_features(
            team=game.home_team,
            is_home=True,
            game_date=game.game_date,
            states=states,
            team_elos=team_elos,
            opponent_win_pct_lookup=opponent_win_pct_lookup,
        )
        away_features = compute_pre_game_features(
            team=game.away_team,
            is_home=False,
            game_date=game.game_date,
            states=states,
            team_elos=team_elos,
            opponent_win_pct_lookup=opponent_win_pct_lookup,
        )

        row = {
            "season": int(game.season),
            "week": int(game.week),
            "game_date": game.game_date.strftime("%Y-%m-%d"),
            "home_team": game.home_team,
            "away_team": game.away_team,
            "divisional_game": int(game.divisional_game),
        }

        for feat in BASE_FEATURES:
            row[f"home_{feat}"] = float(home_features[feat])
            row[f"away_{feat}"] = float(away_features[feat])
            row[f"diff_{feat}"] = float(home_features[feat] - away_features[feat])

        home_win = int(game.home_score > game.away_score)
        score_margin = int(game.home_score - game.away_score)
        row["home_win"] = home_win
        row["score_margin"] = score_margin
        rows.append(row)

        # Elo updates happen after features are computed.
        expected_home = elo_expected(team_elos[game.home_team], team_elos[game.away_team])
        actual_home = float(home_win)
        team_elos[game.home_team] += K_FACTOR * (actual_home - expected_home)
        team_elos[game.away_team] += K_FACTOR * ((1.0 - actual_home) - (1.0 - expected_home))

        update_team_state(
            team=game.home_team,
            opponent=game.away_team,
            game_date=game.game_date,
            scored=int(game.home_score),
            allowed=int(game.away_score),
            yards_allowed=int(game.away_total_yards),
            total_yards=int(game.home_total_yards),
            passing_yards=int(game.home_passing_yards),
            rushing_yards=int(game.home_rushing_yards),
            turnovers_forced=int(game.away_turnovers),
            sacks_made=int(game.home_sacks),
            third_down_conversions=int(game.home_third_down_conversions),
            third_down_attempts=int(game.home_third_down_attempts),
            red_zone_scores=int(game.home_red_zone_scores),
            red_zone_attempts=int(game.home_red_zone_attempts),
            time_of_possession=float(game.home_time_of_possession),
            first_downs=int(game.home_first_downs),
            states=states,
        )

        update_team_state(
            team=game.away_team,
            opponent=game.home_team,
            game_date=game.game_date,
            scored=int(game.away_score),
            allowed=int(game.home_score),
            yards_allowed=int(game.home_total_yards),
            total_yards=int(game.away_total_yards),
            passing_yards=int(game.away_passing_yards),
            rushing_yards=int(game.away_rushing_yards),
            turnovers_forced=int(game.home_turnovers),
            sacks_made=int(game.away_sacks),
            third_down_conversions=int(game.away_third_down_conversions),
            third_down_attempts=int(game.away_third_down_attempts),
            red_zone_scores=int(game.away_red_zone_scores),
            red_zone_attempts=int(game.away_red_zone_attempts),
            time_of_possession=float(game.away_time_of_possession),
            first_downs=int(game.away_first_downs),
            states=states,
        )

    historical_df = pd.DataFrame(rows)
    historical_path = processed_dir / "historical_games.csv"
    historical_df.to_csv(historical_path, index=False)

    opponent_win_pct_lookup = {
        team: (states[team].season_wins / states[team].season_games) if states[team].season_games > 0 else 0.5
        for team in teams
    }

    team_feature_rows = []
    latest_date = raw_df["game_date"].max()
    for team in teams:
        team_features = compute_pre_game_features(
            team=team,
            is_home=False,
            game_date=latest_date,
            states=states,
            team_elos=team_elos,
            opponent_win_pct_lookup=opponent_win_pct_lookup,
        )
        team_feature_rows.append({"team": team, **team_features})

    team_features_df = pd.DataFrame(team_feature_rows).sort_values("team")
    team_features_path = processed_dir / "team_features.csv"
    team_features_df.to_csv(team_features_path, index=False)

    head_to_head = build_head_to_head(raw_df, teams)
    h2h_path = processed_dir / "head_to_head.json"
    with h2h_path.open("w", encoding="utf-8") as f:
        json.dump(head_to_head, f, indent=2)

    print(f"Saved engineered historical dataset to: {historical_path}")
    print(f"Saved current team feature vectors to: {team_features_path}")
    print(f"Saved head-to-head records to: {h2h_path}")
    print(f"Rows in historical dataset: {len(historical_df)}")


if __name__ == "__main__":
    main()
