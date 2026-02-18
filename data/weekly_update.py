"""Weekly intelligence refresh for GridIron Oracle.

Generates `data/processed/team_context.json`, combining optional weekly CSV inputs
(injuries + player form) with model features to produce matchup-ready context scores.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

STATUS_SEVERITY = {
    "out": 1.00,
    "doubtful": 0.75,
    "questionable": 0.45,
    "probable": 0.18,
    "healthy": 0.00,
}

POSITION_WEIGHT = {
    "QB": 2.30,
    "LT": 1.35,
    "RT": 1.25,
    "LG": 1.00,
    "RG": 1.00,
    "C": 1.15,
    "WR": 1.00,
    "RB": 0.75,
    "TE": 0.70,
    "EDGE": 1.10,
    "DE": 1.00,
    "DT": 0.90,
    "LB": 0.85,
    "CB": 0.95,
    "S": 0.75,
    "K": 0.50,
    "P": 0.40,
}

POSITION_GROUP = {
    "QB": "qb",
    "LT": "oline",
    "RT": "oline",
    "LG": "oline",
    "RG": "oline",
    "C": "oline",
    "WR": "offense",
    "RB": "offense",
    "TE": "offense",
    "EDGE": "defense",
    "DE": "defense",
    "DT": "defense",
    "LB": "defense",
    "CB": "defense",
    "S": "defense",
    "K": "special_teams",
    "P": "special_teams",
}

FIRST_NAMES = [
    "Jalen",
    "Micah",
    "Aiden",
    "Trevor",
    "Jordan",
    "Tyler",
    "Devin",
    "Marcus",
    "Evan",
    "Rashad",
    "Caleb",
    "Brandon",
    "Xavier",
    "Isaiah",
    "Darius",
    "Anthony",
]

LAST_NAMES = [
    "Miller",
    "Carter",
    "Thomas",
    "Williams",
    "Anderson",
    "Robinson",
    "Johnson",
    "Taylor",
    "Moore",
    "Davis",
    "Harris",
    "Allen",
    "Lewis",
    "Walker",
    "Hill",
    "Young",
]

FORM_COLUMNS = ["qb_form", "skill_form", "line_form", "defense_form", "recent_trend"]


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value to a bounded interval."""
    return float(max(low, min(high, value)))


def load_teams(root: Path) -> List[str]:
    """Load team abbreviations from metadata."""
    with (root / "web" / "static" / "teams.json").open("r", encoding="utf-8") as f:
        teams = json.load(f)
    return sorted([team["abbreviation"] for team in teams])


def load_team_features(root: Path) -> pd.DataFrame:
    """Load current engineered team features."""
    path = root / "data" / "processed" / "team_features.csv"
    return pd.read_csv(path).set_index("team")


def normalize_series(series: pd.Series) -> pd.Series:
    """Return z-score-like normalization with safe std handling."""
    std = float(series.std())
    if std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - float(series.mean())) / std


def generate_synthetic_injuries(teams: List[str], rng: np.random.Generator) -> pd.DataFrame:
    """Generate a plausible weekly injury report when no CSV is provided."""
    positions = [
        "QB",
        "LT",
        "RT",
        "WR",
        "WR",
        "RB",
        "TE",
        "C",
        "EDGE",
        "DE",
        "DT",
        "LB",
        "CB",
        "S",
    ]
    pos_probs = np.array([0.04, 0.06, 0.06, 0.17, 0.17, 0.09, 0.07, 0.06, 0.08, 0.05, 0.04, 0.05, 0.04, 0.02])

    statuses = ["out", "doubtful", "questionable", "probable"]
    status_probs = np.array([0.10, 0.17, 0.39, 0.34])

    rows: List[dict] = []
    for team in teams:
        count = int(rng.integers(3, 10))
        for _ in range(count):
            position = str(rng.choice(positions, p=pos_probs))
            status = str(rng.choice(statuses, p=status_probs))
            player = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            impact = clamp(
                55
                + 16 * POSITION_WEIGHT.get(position, 0.8)
                + rng.normal(0, 12),
                25,
                99,
            )
            rows.append(
                {
                    "team": team,
                    "player": player,
                    "position": position,
                    "status": status,
                    "impact_score": round(impact, 1),
                }
            )

    return pd.DataFrame(rows)


def generate_synthetic_player_form(team_features: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate player-form inputs from team rolling features."""
    tf = team_features.copy()

    passing_z = normalize_series(tf["avg_passing_yards"])
    rushing_z = normalize_series(tf["avg_rushing_yards"])
    defense_z = -normalize_series(tf["avg_points_allowed"])
    line_z = normalize_series(tf["avg_time_of_possession"]) + normalize_series(tf["avg_rushing_yards"])
    momentum = normalize_series(tf["win_streak"]) + normalize_series(tf["season_win_pct"])

    rows = []
    for team in tf.index:
        qb_form = clamp(70 + 12 * passing_z.loc[team] + rng.normal(0, 6), 35, 99)
        skill_form = clamp(68 + 7 * passing_z.loc[team] + 8 * rushing_z.loc[team] + rng.normal(0, 6), 35, 99)
        line_form = clamp(66 + 7 * line_z.loc[team] + rng.normal(0, 5), 35, 99)
        defense_form = clamp(66 + 11 * defense_z.loc[team] + rng.normal(0, 6), 30, 99)
        recent_trend = clamp(64 + 12 * momentum.loc[team] + rng.normal(0, 8), 20, 99)
        rows.append(
            {
                "team": team,
                "qb_form": round(qb_form, 1),
                "skill_form": round(skill_form, 1),
                "line_form": round(line_form, 1),
                "defense_form": round(defense_form, 1),
                "recent_trend": round(recent_trend, 1),
            }
        )

    return pd.DataFrame(rows)


def load_or_generate_injuries(
    teams: List[str],
    weekly_dir: Path,
    rng: np.random.Generator,
    force_synthetic: bool,
) -> Tuple[pd.DataFrame, str]:
    """Load injury CSV if available; otherwise synthesize."""
    injuries_path = weekly_dir / "injuries.csv"

    if not force_synthetic and injuries_path.exists():
        df = pd.read_csv(injuries_path)
        required = {"team", "player", "position", "status"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"injuries.csv missing required columns: {sorted(missing)}")

        if "impact_score" not in df.columns:
            df["impact_score"] = 70.0

        df["team"] = df["team"].astype(str).str.upper().str.strip()
        df["position"] = df["position"].astype(str).str.upper().str.strip()
        df["status"] = df["status"].astype(str).str.lower().str.strip()
        df = df[df["team"].isin(teams)].copy()

        missing_teams = sorted(set(teams) - set(df["team"].unique()))
        if missing_teams:
            synthetic_fill = generate_synthetic_injuries(missing_teams, rng)
            df = pd.concat([df, synthetic_fill], ignore_index=True)
            source = "csv+synthetic_fill"
        else:
            source = "csv"

        return df, source

    return generate_synthetic_injuries(teams, rng), "synthetic"


def load_or_generate_player_form(
    teams: List[str],
    team_features: pd.DataFrame,
    weekly_dir: Path,
    rng: np.random.Generator,
    force_synthetic: bool,
) -> Tuple[pd.DataFrame, str]:
    """Load player form CSV if available; otherwise synthesize."""
    path = weekly_dir / "player_form.csv"

    if not force_synthetic and path.exists():
        df = pd.read_csv(path)
        required = {"team"}
        if not required.issubset(df.columns):
            raise ValueError("player_form.csv must include a 'team' column")

        for col in FORM_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

        df["team"] = df["team"].astype(str).str.upper().str.strip()
        df = df[df["team"].isin(teams)].copy()

        synthetic = generate_synthetic_player_form(team_features, rng).set_index("team")
        df = df.set_index("team")
        for col in FORM_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(synthetic[col])

        missing_teams = sorted(set(teams) - set(df.index))
        if missing_teams:
            df = pd.concat([df, synthetic.loc[missing_teams]], axis=0)
            source = "csv+synthetic_fill"
        else:
            source = "csv"

        return df.reset_index(), source

    return generate_synthetic_player_form(team_features, rng), "synthetic"


def risk_label(weighted_impact: float) -> str:
    """Convert weighted injury effect into human-readable risk tier."""
    if weighted_impact >= 1.5:
        return "HIGH"
    if weighted_impact >= 0.85:
        return "MEDIUM"
    return "LOW"


def build_team_context(
    teams: List[str],
    team_features: pd.DataFrame,
    injuries_df: pd.DataFrame,
    player_form_df: pd.DataFrame,
) -> Dict[str, dict]:
    """Aggregate per-team weekly context scores and absences."""
    player_form_df = player_form_df.set_index("team")
    context: Dict[str, dict] = {}

    for team in teams:
        injuries = injuries_df[injuries_df["team"] == team].copy()
        form = player_form_df.loc[team]
        tf = team_features.loc[team]

        injury_load = 0.0
        offense_load = 0.0
        defense_load = 0.0
        qb_load = 0.0
        line_load = 0.0
        weighted_events: List[float] = []
        concerns = []

        for row in injuries.itertuples(index=False):
            status = str(row.status).lower()
            position = str(row.position).upper()
            depth_rank = int(getattr(row, "depth_rank", 99)) if not pd.isna(getattr(row, "depth_rank", np.nan)) else 99
            severity = STATUS_SEVERITY.get(status, 0.30)
            position_weight = POSITION_WEIGHT.get(position, 0.80)
            impact = clamp(float(getattr(row, "impact_score", 70.0)), 15, 99) / 100.0
            if depth_rank <= 1:
                depth_multiplier = 1.0
            elif depth_rank == 2:
                depth_multiplier = 0.60
            elif depth_rank == 3:
                depth_multiplier = 0.35
            else:
                depth_multiplier = 0.20
            weighted = severity * position_weight * impact * depth_multiplier

            weighted_events.append(weighted)
            injury_load += weighted
            group = POSITION_GROUP.get(position, "offense")
            if group == "qb":
                qb_load += weighted
                offense_load += weighted * 0.85
            elif group == "oline":
                line_load += weighted
                offense_load += weighted * 0.90
            elif group == "defense":
                defense_load += weighted
            else:
                offense_load += weighted

            if severity >= 0.45:
                concerns.append(
                    {
                        "player": str(row.player),
                        "position": position,
                        "status": status.upper(),
                        "risk": risk_label(weighted),
                    }
                )

        concerns = sorted(concerns, key=lambda item: (item["risk"], item["status"]), reverse=True)[:5]

        # Temper raw sums so weekly scores reflect impactful absences instead of roster volume.
        if weighted_events:
            weighted_events.sort(reverse=True)
            core = sum(weighted_events[:4])
            tail = 0.28 * sum(weighted_events[4:])
            injury_load = (core + tail) / 4.0
        else:
            injury_load = 0.0

        offense_load = offense_load / 3.5
        defense_load = defense_load / 3.5
        line_load = line_load / 2.5

        base_trend = 50 + 70 * (float(tf["season_win_pct"]) - 0.5) + 2.2 * float(tf["win_streak"])
        trend_score = clamp(0.55 * float(form["recent_trend"]) + 0.45 * base_trend, 15, 99)

        qb_availability = clamp(100 - 55 * qb_load, 45, 100)
        offense_health = clamp(100 - 34 * offense_load, 30, 100)
        defense_health = clamp(100 - 34 * defense_load, 30, 100)
        oline_health = clamp(100 - 42 * line_load, 25, 100)
        injury_impact = clamp(38 * injury_load, 0, 100)

        player_form_score = clamp(
            0.38 * float(form["qb_form"])
            + 0.28 * float(form["skill_form"])
            + 0.17 * float(form["line_form"])
            + 0.17 * float(form["defense_form"]),
            20,
            99,
        )

        context[team] = {
            "team": team,
            "injury_impact_score": round(injury_impact, 1),
            "qb_availability_score": round(qb_availability, 1),
            "offense_health_score": round(offense_health, 1),
            "defense_health_score": round(defense_health, 1),
            "offensive_line_health_score": round(oline_health, 1),
            "player_form_score": round(player_form_score, 1),
            "trend_score": round(trend_score, 1),
            "critical_absences": concerns,
        }

    return context


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate weekly context for GridIron Oracle")
    parser.add_argument("--season", type=int, default=2024, help="Season tag for this context snapshot")
    parser.add_argument("--week", type=int, default=18, help="Week tag for this context snapshot")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed used for synthetic fallback generation")
    parser.add_argument(
        "--force-synthetic",
        action="store_true",
        help="Ignore weekly CSV inputs and generate all context synthetically",
    )
    return parser.parse_args()


def main() -> None:
    """Generate weekly context artifact consumed by prediction API and UI."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    root = Path(__file__).resolve().parents[1]
    processed_dir = root / "data" / "processed"
    weekly_dir = root / "data" / "weekly_inputs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    weekly_dir.mkdir(parents=True, exist_ok=True)

    teams = load_teams(root)
    team_features = load_team_features(root)

    injuries_df, injury_source = load_or_generate_injuries(
        teams=teams,
        weekly_dir=weekly_dir,
        rng=rng,
        force_synthetic=args.force_synthetic,
    )

    player_form_df, form_source = load_or_generate_player_form(
        teams=teams,
        team_features=team_features,
        weekly_dir=weekly_dir,
        rng=rng,
        force_synthetic=args.force_synthetic,
    )

    context = build_team_context(
        teams=teams,
        team_features=team_features,
        injuries_df=injuries_df,
        player_form_df=player_form_df,
    )

    meta = {
        "season": int(args.season),
        "week": int(args.week),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "injury_source": injury_source,
        "player_form_source": form_source,
        "scoring_scale": "0-100 (higher is better except injury_impact_score)",
    }

    output_path = processed_dir / "team_context.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"meta": meta, "teams": context}, f, indent=2)

    top_injuries = sorted(context.values(), key=lambda row: row["injury_impact_score"], reverse=True)[:5]

    print(f"Saved weekly context to: {output_path}")
    print(f"Meta: season={meta['season']} week={meta['week']} updated={meta['updated_at']}")
    print(f"Injury source: {injury_source} | Player-form source: {form_source}")
    print("Highest injury burden teams:")
    for row in top_injuries:
        print(
            f"  {row['team']}: injury_impact={row['injury_impact_score']:.1f}, "
            f"qb_availability={row['qb_availability_score']:.1f}, trend={row['trend_score']:.1f}"
        )


if __name__ == "__main__":
    main()
