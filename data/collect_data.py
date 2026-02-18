"""Generate realistic synthetic NFL game data for GridIron Oracle."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

SEASONS = list(range(2018, 2025))
RNG_SEED = 42

BASE_STRENGTH = {
    "KC": 1.25,
    "SF": 1.15,
    "BUF": 1.05,
    "PHI": 1.00,
    "BAL": 0.95,
    "CIN": 0.85,
    "DAL": 0.82,
    "MIA": 0.72,
    "DET": 0.70,
    "GB": 0.62,
    "HOU": 0.45,
    "LAR": 0.42,
    "PIT": 0.38,
    "SEA": 0.35,
    "TB": 0.28,
    "JAX": 0.24,
    "MIN": 0.20,
    "NO": 0.15,
    "CLE": 0.12,
    "IND": 0.06,
    "LAC": 0.04,
    "TEN": -0.03,
    "ATL": -0.08,
    "LV": -0.12,
    "DEN": -0.15,
    "NYJ": -0.20,
    "ARI": -0.45,
    "NYG": -0.48,
    "WAS": -0.55,
    "NE": -0.60,
    "CHI": -0.72,
    "CAR": -1.00,
}

SEASON_ADJUSTMENTS = {
    2018: {"LAR": 0.45, "NO": 0.40, "CHI": 0.20, "KC": 0.22},
    2019: {"SF": 0.38, "BAL": 0.42, "NE": 0.20},
    2020: {"BUF": 0.35, "TB": 0.50, "WAS": 0.12},
    2021: {"CIN": 0.45, "GB": 0.20, "SEA": -0.18},
    2022: {"PHI": 0.46, "MIN": 0.20, "DEN": -0.25},
    2023: {"DET": 0.45, "HOU": 0.42, "CAR": -0.30},
    2024: {"KC": 0.18, "BAL": 0.18, "NYJ": 0.08, "NE": -0.22},
}

COMMON_SCORES = np.array(
    [
        0,
        3,
        6,
        7,
        9,
        10,
        13,
        14,
        16,
        17,
        20,
        21,
        23,
        24,
        27,
        28,
        30,
        31,
        34,
        35,
        38,
        41,
        42,
        45,
        48,
        51,
        54,
    ]
)


def load_teams() -> List[dict]:
    """Load team metadata from static assets."""
    root = Path(__file__).resolve().parents[1]
    teams_path = root / "web" / "static" / "teams.json"
    with teams_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_season_profiles(teams: Sequence[dict], rng: np.random.Generator) -> Dict[int, Dict[str, dict]]:
    """Create season-level offense/defense profiles with year-to-year drift."""
    profiles: Dict[int, Dict[str, dict]] = {}
    previous_strength = {team["abbreviation"]: BASE_STRENGTH[team["abbreviation"]] for team in teams}

    for season in SEASONS:
        season_profiles: Dict[str, dict] = {}
        for team in teams:
            abbr = team["abbreviation"]
            baseline = BASE_STRENGTH[abbr]
            adjustment = SEASON_ADJUSTMENTS.get(season, {}).get(abbr, 0.0)

            if season == SEASONS[0]:
                strength = baseline + adjustment + rng.normal(0, 0.18)
            else:
                strength = (
                    0.62 * previous_strength[abbr]
                    + 0.38 * baseline
                    + adjustment
                    + rng.normal(0, 0.16)
                )

            offense = strength + rng.normal(0, 0.22)
            defense = strength + rng.normal(0, 0.20)
            discipline = rng.normal(0, 0.25)
            pass_bias = float(np.clip(0.56 + rng.normal(0, 0.07), 0.45, 0.72))

            season_profiles[abbr] = {
                "strength": float(strength),
                "offense": float(offense),
                "defense": float(defense),
                "discipline": float(discipline),
                "pass_bias": pass_bias,
            }

        profiles[season] = season_profiles
        previous_strength = {abbr: profile["strength"] for abbr, profile in season_profiles.items()}

    return profiles


def create_bye_map(team_abbrs: Sequence[str], rng: np.random.Generator) -> Dict[int, set]:
    """Assign each team exactly one bye between weeks 5 and 12."""
    shuffled = list(team_abbrs)
    rng.shuffle(shuffled)
    bye_map: Dict[int, set] = {week: set() for week in range(1, 19)}
    bye_weeks = list(range(5, 13))
    for idx, week in enumerate(bye_weeks):
        bye_map[week] = set(shuffled[idx * 4 : (idx + 1) * 4])
    return bye_map


def pair_teams_for_week(
    active_teams: Sequence[str],
    played_counts: Dict[Tuple[str, str], int],
    division_lookup: Dict[str, str],
    rng: np.random.Generator,
) -> List[Tuple[str, str]]:
    """Create weekly pairings while minimizing repeats and keeping some divisional games."""

    def pair_key(a: str, b: str) -> Tuple[str, str]:
        return tuple(sorted((a, b)))

    for _ in range(300):
        unpaired = set(active_teams)
        games: List[Tuple[str, str]] = []
        failed = False

        while unpaired:
            team = min(
                unpaired,
                key=lambda t: sum(1 for o in unpaired if o != t and played_counts[pair_key(t, o)] == 0),
            )
            candidates = [c for c in unpaired if c != team]
            if not candidates:
                failed = True
                break

            def candidate_score(opponent: str) -> Tuple[float, float]:
                key = pair_key(team, opponent)
                same_div = division_lookup[team] == division_lookup[opponent]
                repeat_penalty = played_counts[key] * 2.0
                div_bonus = -0.6 if same_div else 0.0
                jitter = float(rng.uniform(-0.2, 0.2))
                return repeat_penalty + div_bonus + jitter, rng.random()

            candidates.sort(key=candidate_score)
            opponent = candidates[0]

            games.append((team, opponent))
            unpaired.remove(team)
            unpaired.remove(opponent)

        if failed:
            continue

        return games

    raise RuntimeError("Could not build weekly schedule after many attempts")


def realistic_score(value: float, rng: np.random.Generator) -> int:
    """Convert a continuous score expectation into football-like final points."""
    value = float(np.clip(value, 0, 56))
    if rng.random() < 0.70:
        score = int(COMMON_SCORES[np.argmin(np.abs(COMMON_SCORES - value))])
    else:
        score = int(np.clip(np.round(value + rng.normal(0, 1.4)), 0, 56))

    # Rare one-point safety style outcomes remain possible but uncommon.
    if score % 7 in {1, 2, 5} and rng.random() < 0.65:
        score += int(rng.choice([-1, 1]))
        score = int(np.clip(score, 0, 56))

    return score


def team_box_stats(
    points: int,
    offense_rating: float,
    opp_def_rating: float,
    pass_bias: float,
    discipline: float,
    margin: float,
    turnovers: int,
    sacks_made: int,
    top_minutes: float,
    rng: np.random.Generator,
) -> dict:
    """Generate realistic offensive/discipline stats correlated to points and matchup."""
    matchup = offense_rating - opp_def_rating

    total_yards = int(
        np.clip(
            np.round(185 + points * 8.4 + matchup * 36 + rng.normal(0, 30)),
            235,
            520,
        )
    )

    pass_share = float(np.clip(pass_bias + rng.normal(0, 0.05), 0.45, 0.75))
    passing_yards = int(np.clip(np.round(total_yards * pass_share + rng.normal(0, 15)), 140, 360))
    rushing_yards = int(np.clip(np.round(total_yards - passing_yards + rng.normal(0, 10)), 55, 230))

    third_down_attempts = int(np.clip(np.round(rng.normal(12, 2.0)), 8, 18))
    third_pct = float(
        np.clip(
            0.34 + 0.06 * matchup + 0.005 * (points - 21) - 0.02 * turnovers + rng.normal(0, 0.05),
            0.20,
            0.68,
        )
    )
    third_down_conversions = int(np.clip(np.round(third_down_attempts * third_pct), 1, third_down_attempts))

    red_zone_attempts = int(np.clip(np.round(1.3 + points / 7.0 + rng.normal(0, 1.0)), 1, 7))
    red_zone_pct = float(np.clip(0.48 + 0.08 * matchup + rng.normal(0, 0.08), 0.25, 0.92))
    red_zone_scores = int(np.clip(np.round(red_zone_attempts * red_zone_pct), 0, red_zone_attempts))

    penalties = int(
        np.clip(np.round(rng.poisson(max(2.5, 6.0 - discipline * 1.1 + abs(margin) * 0.03))), 3, 12)
    )
    penalty_yards = int(np.clip(np.round(penalties * (8.3 + rng.normal(0, 1.4))), 20, 120))

    first_downs = int(
        np.clip(
            np.round(9 + total_yards / 18.0 + third_down_conversions * 0.38 + rng.normal(0, 1.8)),
            12,
            30,
        )
    )

    return {
        "total_yards": total_yards,
        "passing_yards": passing_yards,
        "rushing_yards": rushing_yards,
        "turnovers": int(turnovers),
        "sacks": int(np.clip(sacks_made, 0, 7)),
        "third_down_conversions": third_down_conversions,
        "third_down_attempts": third_down_attempts,
        "red_zone_scores": red_zone_scores,
        "red_zone_attempts": red_zone_attempts,
        "time_of_possession": round(float(np.clip(top_minutes, 25.0, 35.0)), 2),
        "penalties": penalties,
        "penalty_yards": penalty_yards,
        "first_downs": first_downs,
    }


def generate_schedule_and_games() -> pd.DataFrame:
    """Generate a full synthetic regular season dataset (2018-2024)."""
    rng = np.random.default_rng(RNG_SEED)
    teams = load_teams()
    team_abbrs = [t["abbreviation"] for t in teams]
    division_lookup = {t["abbreviation"]: f"{t['conference']}_{t['division']}" for t in teams}

    season_profiles = build_season_profiles(teams, rng)
    rows: List[dict] = []

    for season in SEASONS:
        bye_map = create_bye_map(team_abbrs, rng)
        played_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        home_counts = defaultdict(int)
        form = {abbr: float(rng.normal(0, 0.10)) for abbr in team_abbrs}

        season_start = datetime(season, 9, 5)  # Thursday anchor

        for week in range(1, 19):
            bye_teams = bye_map.get(week, set())
            active_teams = [team for team in team_abbrs if team not in bye_teams]
            weekly_pairings = pair_teams_for_week(active_teams, played_counts, division_lookup, rng)

            for team_a, team_b in weekly_pairings:
                pair = tuple(sorted((team_a, team_b)))
                played_counts[pair] += 1

                if home_counts[team_a] + 1 < home_counts[team_b]:
                    home_team, away_team = team_a, team_b
                elif home_counts[team_b] + 1 < home_counts[team_a]:
                    home_team, away_team = team_b, team_a
                else:
                    home_team, away_team = (team_a, team_b) if rng.random() < 0.5 else (team_b, team_a)

                home_counts[home_team] += 1

                home_profile = season_profiles[season][home_team]
                away_profile = season_profiles[season][away_team]
                divisional_game = division_lookup[home_team] == division_lookup[away_team]

                home_attack = home_profile["offense"] + form[home_team]
                away_attack = away_profile["offense"] + form[away_team]
                home_def = home_profile["defense"]
                away_def = away_profile["defense"]

                home_adv = 2.30
                if divisional_game:
                    home_adv *= 0.88

                matchup_home = home_attack - away_def
                matchup_away = away_attack - home_def

                expected_margin = home_adv + 3.7 * (matchup_home - matchup_away) + rng.normal(0, 2.2)
                margin_sd = 9.5 if divisional_game else 11.8
                realized_margin = float(rng.normal(expected_margin, margin_sd))

                expected_total = 44.0 + 1.9 * (home_attack + away_attack - home_def - away_def) + rng.normal(0, 3.2)
                total_sd = 6.4 if divisional_game else 7.4
                realized_total = float(np.clip(rng.normal(expected_total, total_sd), 24, 68))

                home_score_cont = (realized_total + realized_margin) / 2.0
                away_score_cont = realized_total - home_score_cont

                home_score = realistic_score(home_score_cont, rng)
                away_score = realistic_score(away_score_cont, rng)

                if home_score == away_score:
                    if realized_margin >= 0:
                        home_score += 3
                    else:
                        away_score += 3

                score_margin = home_score - away_score

                day_offset = int(rng.choice([0, 3, 4], p=[0.17, 0.71, 0.12]))
                game_date = season_start + timedelta(days=(week - 1) * 7 + day_offset)

                home_turnover_lambda = np.clip(
                    1.25 - 0.20 * home_attack + 0.17 * away_def + max(0, 20 - home_score) / 85,
                    0.35,
                    2.80,
                )
                away_turnover_lambda = np.clip(
                    1.25 - 0.20 * away_attack + 0.17 * home_def + max(0, 20 - away_score) / 85,
                    0.35,
                    2.80,
                )

                home_turnovers = int(np.clip(rng.poisson(home_turnover_lambda), 0, 4))
                away_turnovers = int(np.clip(rng.poisson(away_turnover_lambda), 0, 4))

                home_sacks = int(
                    np.clip(
                        rng.poisson(np.clip(2.1 + 0.55 * home_def - 0.35 * away_attack + rng.normal(0, 0.2), 0.5, 5.5)),
                        0,
                        7,
                    )
                )
                away_sacks = int(
                    np.clip(
                        rng.poisson(np.clip(2.1 + 0.55 * away_def - 0.35 * home_attack + rng.normal(0, 0.2), 0.5, 5.5)),
                        0,
                        7,
                    )
                )

                home_top = float(np.clip(30.0 + score_margin * 0.20 + rng.normal(0, 1.6), 25.0, 35.0))
                away_top = float(np.clip(60.0 - home_top + rng.normal(0, 0.6), 25.0, 35.0))

                home_stats = team_box_stats(
                    points=home_score,
                    offense_rating=home_attack,
                    opp_def_rating=away_def,
                    pass_bias=home_profile["pass_bias"],
                    discipline=home_profile["discipline"],
                    margin=score_margin,
                    turnovers=home_turnovers,
                    sacks_made=home_sacks,
                    top_minutes=home_top,
                    rng=rng,
                )
                away_stats = team_box_stats(
                    points=away_score,
                    offense_rating=away_attack,
                    opp_def_rating=home_def,
                    pass_bias=away_profile["pass_bias"],
                    discipline=away_profile["discipline"],
                    margin=-score_margin,
                    turnovers=away_turnovers,
                    sacks_made=away_sacks,
                    top_minutes=away_top,
                    rng=rng,
                )

                rows.append(
                    {
                        "season": season,
                        "week": week,
                        "game_date": game_date.strftime("%Y-%m-%d"),
                        "home_team": home_team,
                        "away_team": away_team,
                        "home_score": home_score,
                        "away_score": away_score,
                        "divisional_game": int(divisional_game),
                        **{f"home_{k}": v for k, v in home_stats.items()},
                        **{f"away_{k}": v for k, v in away_stats.items()},
                    }
                )

                # Momentum drift after result.
                if score_margin > 0:
                    form[home_team] += 0.02
                    form[away_team] -= 0.02
                else:
                    form[home_team] -= 0.02
                    form[away_team] += 0.02

                form[home_team] = float(np.clip(form[home_team], -0.45, 0.45))
                form[away_team] = float(np.clip(form[away_team], -0.45, 0.45))

    return pd.DataFrame(rows)


def main() -> None:
    """Entrypoint for synthetic data generation."""
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    games_df = generate_schedule_and_games().sort_values(["season", "week", "game_date", "home_team"])
    output_path = raw_dir / "nfl_games_raw.csv"
    games_df.to_csv(output_path, index=False)

    home_win_rate = float((games_df["home_score"] > games_df["away_score"]).mean())
    mean_total = float((games_df["home_score"] + games_df["away_score"]).mean())
    mean_margin = float((games_df["home_score"] - games_df["away_score"]).abs().mean())

    print(f"Saved raw synthetic games to: {output_path}")
    print(f"Rows: {len(games_df)}")
    print(f"Home win rate: {home_win_rate:.3f}")
    print(f"Avg total points: {mean_total:.2f}")
    print(f"Avg absolute margin: {mean_margin:.2f}")


if __name__ == "__main__":
    main()
