"""Sync real NFL team data for GridIron Oracle.

Downloads nflverse public datasets, builds current team rosters,
generates weekly injury/player-form inputs, and refreshes context.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

TEAM_CODE_MAP = {
    "LA": "LAR",
    "JAC": "JAX",
}

STATUS_TO_HEALTH = {
    "ACT": "healthy",
    "INA": "out",
    "RES": "out",
    "DEV": "questionable",
    "EXE": "out",
    "RET": "out",
    "CUT": "out",
    "TRD": "out",
    "TRC": "out",
}

POSITION_IMPACT = {
    "QB": 2.4,
    "LT": 1.35,
    "RT": 1.30,
    "LG": 1.05,
    "RG": 1.05,
    "C": 1.20,
    "WR": 1.00,
    "RB": 0.85,
    "TE": 0.82,
    "DE": 1.05,
    "DT": 0.92,
    "EDGE": 1.10,
    "LB": 0.85,
    "CB": 1.00,
    "S": 0.80,
    "FS": 0.80,
    "SS": 0.80,
    "K": 0.55,
    "P": 0.45,
}


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser(description="Sync real NFL rosters/injuries/context from nflverse")
    parser.add_argument("--season", type=int, default=2025, help="Season to sync (default: 2025)")
    parser.add_argument("--week", type=int, default=None, help="Optional target week override")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download of external source files even if already present",
    )
    return parser.parse_args()


def canonical_team(value: str) -> str:
    """Map source team abbreviations to project abbreviations."""
    v = str(value).upper().strip()
    return TEAM_CODE_MAP.get(v, v)


def ensure_parent(path: Path) -> None:
    """Create parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)


def download_to_file(url: str, path: Path, refresh: bool) -> None:
    """Download a URL to disk (or skip if already present)."""
    ensure_parent(path)
    if path.exists() and not refresh:
        return

    with urlopen(url, timeout=60) as response:
        data = response.read()

    path.write_bytes(data)


def try_download(url: str, path: Path, refresh: bool) -> bool:
    """Attempt to download a file, returning success boolean."""
    try:
        download_to_file(url, path, refresh)
        return True
    except (HTTPError, URLError, TimeoutError):
        return False


def load_teams(root: Path) -> list[str]:
    """Load canonical team abbreviations from metadata."""
    with (root / "web" / "static" / "teams.json").open("r", encoding="utf-8") as f:
        teams = json.load(f)
    return sorted([team["abbreviation"] for team in teams])


def z_to_score(series: pd.Series, center: float = 70.0, scale: float = 12.0) -> pd.Series:
    """Convert a metric series to a bounded 25-99 score scale."""
    std = float(series.std())
    if std == 0 or np.isnan(std):
        z = pd.Series(0.0, index=series.index)
    else:
        z = (series - float(series.mean())) / std
    return (center + scale * z).clip(lower=25, upper=99)


def read_csv_safe(path: Path, **kwargs) -> pd.DataFrame:
    """Read CSV with consistent defaults."""
    return pd.read_csv(path, low_memory=False, **kwargs)


def build_team_rosters(
    roster_df: pd.DataFrame,
    depth_df: pd.DataFrame,
    teams: list[str],
    target_week: int | None,
) -> tuple[dict, dict, dict]:
    """Build roster payload and lookup tables for latest team snapshots."""
    roster_df = roster_df.copy()
    roster_df["team"] = roster_df["team"].map(canonical_team)
    roster_df = roster_df[roster_df["team"].isin(teams)]
    if "game_type" in roster_df.columns:
        roster_df = roster_df[roster_df["game_type"] == "REG"].copy()

    if target_week is None:
        week_team_counts = roster_df.groupby("week")["team"].nunique().sort_index()
        full_weeks = week_team_counts[week_team_counts == len(teams)]
        if not full_weeks.empty:
            target_week = int(full_weeks.index.max())
        else:
            target_week = int(roster_df["week"].max())

    team_latest_weeks = {team: int(target_week) for team in teams}
    roster_latest = roster_df[roster_df["week"] == int(target_week)].copy()
    missing_teams = sorted(set(teams) - set(roster_latest["team"].unique()))
    if missing_teams:
        fallback = (
            roster_df[roster_df["team"].isin(missing_teams)]
            .sort_values(["team", "week"])
            .groupby("team", group_keys=False)
            .tail(1)
        )
        for team in missing_teams:
            team_latest_weeks[team] = int(fallback[fallback["team"] == team]["week"].iloc[0])
        roster_latest = pd.concat([roster_latest, fallback], ignore_index=True)

    depth_df = depth_df.copy()
    depth_df["team"] = depth_df["team"].map(canonical_team)
    depth_df = depth_df[depth_df["team"].isin(teams)]
    depth_df["dt"] = pd.to_datetime(depth_df["dt"], errors="coerce", utc=True)

    latest_depth_rows = []
    for team in teams:
        tdf = depth_df[depth_df["team"] == team]
        if tdf.empty:
            continue
        latest_dt = tdf["dt"].max()
        latest_depth_rows.append(tdf[tdf["dt"] == latest_dt])

    depth_latest = pd.concat(latest_depth_rows, ignore_index=True) if latest_depth_rows else pd.DataFrame(columns=depth_df.columns)

    depth_rank_lookup = {}
    starter_lookup = {team: [] for team in teams}

    for row in depth_latest.itertuples(index=False):
        key = (row.team, str(row.player_name).strip().lower())
        rank = int(row.pos_rank) if not pd.isna(row.pos_rank) else 99
        depth_rank_lookup[key] = min(rank, depth_rank_lookup.get(key, rank))

    for team in teams:
        team_depth = depth_latest[(depth_latest["team"] == team) & (depth_latest["pos_rank"] == 1)]
        if team_depth.empty:
            continue

        # Keep one starter per listed slot.
        seen = set()
        starters = []
        for row in team_depth.sort_values(["pos_abb", "player_name"]).itertuples(index=False):
            slot = str(row.pos_abb)
            if slot in seen:
                continue
            seen.add(slot)
            starters.append(
                {
                    "position": slot,
                    "player": str(row.player_name),
                    "group": str(row.pos_grp),
                }
            )
        starter_lookup[team] = starters

    roster_payload = {
        "meta": {
            "source": "nflverse weekly_rosters + depth_charts",
            "snapshot_week": int(target_week),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        "teams": {},
    }

    for team in teams:
        tdf = roster_latest[roster_latest["team"] == team].copy()

        status_order = {"ACT": 0, "INA": 1, "RES": 2, "DEV": 3}
        tdf["status_rank"] = tdf["status"].map(status_order).fillna(9)
        tdf = tdf.sort_values(["status_rank", "position", "full_name"])

        players = []
        for row in tdf.itertuples(index=False):
            players.append(
                {
                    "name": str(row.full_name),
                    "position": str(row.position),
                    "depth_chart_position": str(row.depth_chart_position) if not pd.isna(row.depth_chart_position) else "",
                    "jersey_number": int(row.jersey_number) if not pd.isna(row.jersey_number) else None,
                    "status": str(row.status),
                    "status_code": str(row.status_description_abbr) if not pd.isna(row.status_description_abbr) else "",
                    "years_exp": int(row.years_exp) if not pd.isna(row.years_exp) else None,
                }
            )

        roster_payload["teams"][team] = {
            "team": team,
            "week": int(team_latest_weeks.get(team, target_week)),
            "counts": {
                "active": int((tdf["status"] == "ACT").sum()),
                "inactive": int((tdf["status"] == "INA").sum()),
                "reserve": int((tdf["status"] == "RES").sum()),
                "practice_or_dev": int((tdf["status"] == "DEV").sum()),
                "total": int(len(tdf)),
            },
            "starters": starter_lookup.get(team, []),
            "players": players,
        }

    return roster_payload, depth_rank_lookup, starter_lookup


def build_injury_inputs(
    roster_payload: dict,
    depth_rank_lookup: dict,
) -> list[dict]:
    """Create `injuries.csv` rows from current roster designations."""
    rows: list[dict] = []
    by_team: dict[str, list[dict]] = {team: [] for team in roster_payload["teams"]}

    for team, payload in roster_payload["teams"].items():
        for player in payload["players"]:
            status = player["status"]
            if status not in {"INA", "RES", "EXE"}:
                continue

            mapped = STATUS_TO_HEALTH.get(status, "questionable")
            pos = player["position"]
            pos_weight = POSITION_IMPACT.get(pos, 0.85)
            rank_key = (team, player["name"].strip().lower())
            rank = depth_rank_lookup.get(rank_key, 5)

            if rank <= 1:
                depth_bonus = 22
            elif rank == 2:
                depth_bonus = 12
            elif rank == 3:
                depth_bonus = 7
            else:
                depth_bonus = 3

            base = 54 + 17 * pos_weight + depth_bonus
            impact = float(np.clip(base, 25, 99))
            if status == "INA":
                mapped = "questionable"
                impact *= 0.48
            elif status == "RES":
                mapped = "doubtful"
                impact *= 0.72
            elif status == "EXE":
                mapped = "out"
                impact *= 0.85

            row = {
                "team": team,
                "player": player["name"],
                "position": pos,
                "status": mapped,
                "impact_score": round(impact, 1),
                "depth_rank": int(rank),
            }
            # Ignore low-impact reserve designations to avoid over-penalizing depth.
            if impact < 68 and rank > 3:
                continue

            by_team[team].append(row)

    for team, team_rows in by_team.items():
        if not team_rows:
            continue
        team_rows.sort(key=lambda r: float(r["impact_score"]), reverse=True)
        rows.extend(team_rows[:10])

    # Ensure each team has at least one row for pipeline stability.
    teams_with_rows = {row["team"] for row in rows}
    for team in roster_payload["teams"]:
        if team not in teams_with_rows:
            rows.append(
                {
                    "team": team,
                    "player": "No Reported Major Absence",
                    "position": "TEAM",
                    "status": "healthy",
                    "impact_score": 20.0,
                    "depth_rank": 99,
                }
            )

    rows.sort(key=lambda r: (r["team"], -float(r["impact_score"]), r["player"]))
    return rows


def build_player_form_inputs(
    team_stats_df: pd.DataFrame,
    player_stats_df: pd.DataFrame,
    teams: list[str],
) -> list[dict]:
    """Compute team-level player/form trend scores from recent real stats."""
    team_stats_df = team_stats_df.copy()
    player_stats_df = player_stats_df.copy()

    for df in (team_stats_df, player_stats_df):
        df["team"] = df["team"].map(canonical_team)

    if "season_type" in team_stats_df.columns:
        team_stats_df = team_stats_df[team_stats_df["season_type"] == "REG"].copy()
    if "season_type" in player_stats_df.columns:
        player_stats_df = player_stats_df[player_stats_df["season_type"] == "REG"].copy()

    team_stats_df = team_stats_df[team_stats_df["team"].isin(teams)]
    player_stats_df = player_stats_df[player_stats_df["team"].isin(teams)]

    for col in [
        "passing_epa",
        "rushing_epa",
        "sacks_suffered",
        "rushing_yards",
        "def_sacks",
        "def_interceptions",
        "def_fumbles_forced",
        "passing_tds",
        "rushing_tds",
        "passing_interceptions",
        "rushing_fumbles_lost",
    ]:
        if col in team_stats_df.columns:
            team_stats_df[col] = pd.to_numeric(team_stats_df[col], errors="coerce").fillna(0.0)

    for col in [
        "passing_epa",
        "passing_yards",
        "passing_tds",
        "passing_interceptions",
        "rushing_epa",
        "receiving_epa",
        "fantasy_points",
    ]:
        if col in player_stats_df.columns:
            player_stats_df[col] = pd.to_numeric(player_stats_df[col], errors="coerce").fillna(0.0)

    # Keep recent window per team.
    team_stats_df = team_stats_df.sort_values(["team", "week"])
    recent_team = team_stats_df.groupby("team", group_keys=False).tail(5)

    team_metrics = pd.DataFrame(index=teams)
    grouped_recent = recent_team.groupby("team")

    team_metrics["line_metric"] = grouped_recent.apply(
        lambda g: float((0.9 * g["rushing_epa"].mean()) + (0.015 * g["rushing_yards"].mean()) - (0.55 * g["sacks_suffered"].mean()))
    )
    team_metrics["def_metric"] = grouped_recent.apply(
        lambda g: float((1.2 * g["def_sacks"].mean()) + (2.1 * g["def_interceptions"].mean()) + (1.4 * g["def_fumbles_forced"].mean()))
    )
    team_metrics["trend_metric"] = grouped_recent.apply(
        lambda g: float(
            (g["passing_epa"].tail(3).mean() + g["rushing_epa"].tail(3).mean())
            - (g["passing_epa"].head(2).mean() + g["rushing_epa"].head(2).mean())
            + 0.6 * ((g["passing_tds"] + g["rushing_tds"]).mean())
            - 0.9 * ((g["passing_interceptions"] + g["rushing_fumbles_lost"]).mean())
        )
    )

    # QB and skill metrics from player stats.
    player_stats_df = player_stats_df.sort_values(["team", "week"])
    recent_player = player_stats_df.groupby(["team", "player_id"], group_keys=False).tail(5)

    qb_metrics = {}
    skill_metrics = {}

    for team in teams:
        team_players = recent_player[recent_player["team"] == team]

        qbs = team_players[team_players["position"] == "QB"]
        if qbs.empty:
            qb_metrics[team] = np.nan
        else:
            qb_by_player = qbs.groupby("player_id").agg(
                passing_epa=("passing_epa", "mean"),
                passing_yards=("passing_yards", "mean"),
                passing_tds=("passing_tds", "mean"),
                passing_interceptions=("passing_interceptions", "mean"),
            )
            qb_by_player["score"] = (
                1.1 * qb_by_player["passing_epa"]
                + 0.014 * qb_by_player["passing_yards"]
                + 0.85 * qb_by_player["passing_tds"]
                - 1.05 * qb_by_player["passing_interceptions"]
            )
            qb_metrics[team] = float(qb_by_player["score"].max())

        skills = team_players[team_players["position"].isin(["WR", "RB", "TE"])]
        if skills.empty:
            skill_metrics[team] = np.nan
        else:
            skill_by_player = skills.groupby("player_id").agg(
                fantasy_points=("fantasy_points", "mean"),
                rushing_epa=("rushing_epa", "mean"),
                receiving_epa=("receiving_epa", "mean"),
            )
            skill_by_player["score"] = (
                0.65 * skill_by_player["fantasy_points"]
                + 1.05 * skill_by_player["rushing_epa"]
                + 1.15 * skill_by_player["receiving_epa"]
            )
            skill_metrics[team] = float(skill_by_player["score"].nlargest(4).mean())

    team_metrics["qb_metric"] = pd.Series(qb_metrics)
    team_metrics["skill_metric"] = pd.Series(skill_metrics)

    # Fill any gaps with column median.
    for col in ["qb_metric", "skill_metric", "line_metric", "def_metric", "trend_metric"]:
        median = float(team_metrics[col].median()) if not np.isnan(float(team_metrics[col].median())) else 0.0
        team_metrics[col] = team_metrics[col].fillna(median)

    out = pd.DataFrame(index=teams)
    out["qb_form"] = z_to_score(team_metrics["qb_metric"])
    out["skill_form"] = z_to_score(team_metrics["skill_metric"])
    out["line_form"] = z_to_score(team_metrics["line_metric"])
    out["defense_form"] = z_to_score(team_metrics["def_metric"])
    out["recent_trend"] = z_to_score(team_metrics["trend_metric"], center=65.0, scale=14.0)

    out = out.round(1).reset_index().rename(columns={"index": "team"})
    return out.to_dict(orient="records")


def write_csv(rows: list[dict], path: Path) -> None:
    """Write list-of-dict rows to CSV."""
    ensure_parent(path)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Entrypoint for real NFL data sync."""
    args = parse_args()

    root = Path(__file__).resolve().parents[1]
    external_dir = root / "data" / "external"
    weekly_inputs_dir = root / "data" / "weekly_inputs"
    processed_dir = root / "data" / "processed"

    external_dir.mkdir(parents=True, exist_ok=True)
    weekly_inputs_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    teams = load_teams(root)

    urls = {
        "rosters": f"https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{args.season}.csv",
        "depth": f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{args.season}.csv",
        "player_stats": f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{args.season}.csv",
        "team_stats": f"https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{args.season}.csv",
    }

    files = {
        "rosters": external_dir / f"roster_weekly_{args.season}.csv",
        "depth": external_dir / f"depth_charts_{args.season}.csv",
        "player_stats": external_dir / f"stats_player_week_{args.season}.csv",
        "team_stats": external_dir / f"stats_team_week_{args.season}.csv",
    }

    for key in ["rosters", "depth", "player_stats", "team_stats"]:
        ok = try_download(urls[key], files[key], refresh=args.refresh)
        if not ok and not files[key].exists():
            raise RuntimeError(f"Unable to download required source: {urls[key]}")

    roster_df = read_csv_safe(files["rosters"])
    depth_df = read_csv_safe(files["depth"])
    player_stats_df = read_csv_safe(files["player_stats"])
    team_stats_df = read_csv_safe(files["team_stats"])

    roster_payload, depth_rank_lookup, _ = build_team_rosters(
        roster_df=roster_df,
        depth_df=depth_df,
        teams=teams,
        target_week=args.week,
    )

    injuries_rows = build_injury_inputs(roster_payload, depth_rank_lookup)
    player_form_rows = build_player_form_inputs(team_stats_df, player_stats_df, teams)

    rosters_out = processed_dir / "team_rosters.json"
    injuries_out = weekly_inputs_dir / "injuries.csv"
    player_form_out = weekly_inputs_dir / "player_form.csv"

    rosters_out.write_text(json.dumps(roster_payload, indent=2), encoding="utf-8")
    write_csv(injuries_rows, injuries_out)
    write_csv(player_form_rows, player_form_out)

    latest_week = int(roster_payload["meta"]["snapshot_week"])

    subprocess.run(
        [
            "python3",
            str(root / "data" / "weekly_update.py"),
            "--season",
            str(args.season),
            "--week",
            str(latest_week),
        ],
        check=True,
        cwd=str(root),
    )

    print(f"Saved roster snapshot: {rosters_out}")
    print(f"Saved injury input: {injuries_out} ({len(injuries_rows)} rows)")
    print(f"Saved player-form input: {player_form_out} ({len(player_form_rows)} rows)")
    print(f"Weekly context refreshed for season={args.season}, week={latest_week}")


if __name__ == "__main__":
    main()
