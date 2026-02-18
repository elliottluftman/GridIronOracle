"""Prediction interface for GridIron Oracle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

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

DEFAULT_CONTEXT = {
    "injury_impact_score": 35.0,
    "qb_availability_score": 84.0,
    "offense_health_score": 82.0,
    "defense_health_score": 82.0,
    "offensive_line_health_score": 80.0,
    "player_form_score": 78.0,
    "trend_score": 76.0,
    "critical_absences": [],
}


class GamePredictor:
    """Load model assets and produce matchup predictions."""

    def __init__(self) -> None:
        root = Path(__file__).resolve().parents[1]
        save_dir = root / "models" / "saved"

        self.classifier = joblib.load(save_dir / "classifier.pkl")
        self.regressor = joblib.load(save_dir / "regressor.pkl")
        self.scaler = joblib.load(save_dir / "scaler.pkl")

        with (save_dir / "feature_names.json").open("r", encoding="utf-8") as f:
            self.feature_names = json.load(f)

        with (root / "data" / "processed" / "head_to_head.json").open("r", encoding="utf-8") as f:
            self.head_to_head = json.load(f)

        self.team_features_df = pd.read_csv(root / "data" / "processed" / "team_features.csv")
        self.team_features_df = self.team_features_df.set_index("team")

        historical_df = pd.read_csv(root / "data" / "processed" / "historical_games.csv")
        self.home_win_rate = float(historical_df["home_win"].mean())

        self.team_name_map = self._load_team_names(root)
        self.importance_map = self._build_importance_map()
        self.context_meta, self.team_context = self._load_weekly_context(root)
        self.roster_meta, self.team_rosters = self._load_team_rosters(root)

    @staticmethod
    def _load_team_names(root: Path) -> Dict[str, str]:
        with (root / "web" / "static" / "teams.json").open("r", encoding="utf-8") as f:
            teams = json.load(f)
        return {team["abbreviation"]: team["name"] for team in teams}

    def _load_weekly_context(self, root: Path) -> Tuple[dict, Dict[str, dict]]:
        """Load weekly context data if available, otherwise initialize defaults."""
        path = root / "data" / "processed" / "team_context.json"

        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            meta = payload.get("meta", {})
            teams = payload.get("teams", {})
        else:
            meta = {
                "season": 2024,
                "week": 18,
                "updated_at": "not_available",
                "injury_source": "none",
                "player_form_source": "none",
            }
            teams = {}

        context = {}
        for team in self.team_name_map:
            raw = teams.get(team, {})
            merged = {**DEFAULT_CONTEXT, **raw}
            merged["team"] = team
            merged["critical_absences"] = list(merged.get("critical_absences", []))
            for key in [
                "injury_impact_score",
                "qb_availability_score",
                "offense_health_score",
                "defense_health_score",
                "offensive_line_health_score",
                "player_form_score",
                "trend_score",
            ]:
                merged[key] = float(merged[key])
            context[team] = merged

        return meta, context

    def _context_for_team(self, team: str) -> dict:
        return {**DEFAULT_CONTEXT, **self.team_context.get(team, {}), "team": team}

    def _load_team_rosters(self, root: Path) -> Tuple[dict, Dict[str, dict]]:
        """Load synchronized team roster snapshots if available."""
        path = root / "data" / "processed" / "team_rosters.json"
        if not path.exists():
            return {"source": "none", "snapshot_week": None, "updated_at": "not_available"}, {}

        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = payload.get("meta", {})
        teams = payload.get("teams", {})
        return meta, teams

    def _roster_snapshot(self, team: str) -> dict:
        payload = self.team_rosters.get(team, {})
        return {
            "team": team,
            "week": payload.get("week"),
            "counts": payload.get("counts", {}),
            "starters": payload.get("starters", [])[:10],
        }

    def _build_importance_map(self) -> Dict[str, float]:
        if hasattr(self.classifier, "feature_importances_"):
            raw = np.asarray(self.classifier.feature_importances_, dtype=float)
        elif hasattr(self.classifier, "coef_"):
            raw = np.abs(np.asarray(self.classifier.coef_).ravel())
        else:
            raw = np.ones(len(self.feature_names), dtype=float)

        if raw.sum() == 0:
            raw = np.ones(len(self.feature_names), dtype=float)

        raw = raw / raw.sum()
        return {name: float(value) for name, value in zip(self.feature_names, raw)}

    def _team_rank(self, metric: str, team: str, ascending: bool = False) -> int:
        series = self.team_features_df[metric]
        ranked = series.rank(ascending=ascending, method="min")
        return int(ranked.loc[team])

    def _apply_weekly_adjustments(
        self,
        home: str,
        away: str,
        base_home_prob: float,
        base_margin: float,
    ) -> Tuple[float, float, Dict[str, float], dict, dict]:
        """Adjust model output with weekly injury/player availability context."""
        home_ctx = self._context_for_team(home)
        away_ctx = self._context_for_team(away)

        context_diffs = {
            "context_injury_impact": float(home_ctx["injury_impact_score"] - away_ctx["injury_impact_score"]),
            "context_qb_availability": float(home_ctx["qb_availability_score"] - away_ctx["qb_availability_score"]),
            "context_offense_health": float(home_ctx["offense_health_score"] - away_ctx["offense_health_score"]),
            "context_defense_health": float(home_ctx["defense_health_score"] - away_ctx["defense_health_score"]),
            "context_oline_health": float(
                home_ctx["offensive_line_health_score"] - away_ctx["offensive_line_health_score"]
            ),
            "context_player_form": float(home_ctx["player_form_score"] - away_ctx["player_form_score"]),
            "context_trend": float(home_ctx["trend_score"] - away_ctx["trend_score"]),
        }

        # Lower injury impact is better; other context scores are better when higher.
        delta = (
            -0.0017 * context_diffs["context_injury_impact"]
            + 0.0020 * context_diffs["context_qb_availability"]
            + 0.0015 * context_diffs["context_offense_health"]
            + 0.0013 * context_diffs["context_defense_health"]
            + 0.0012 * context_diffs["context_oline_health"]
            + 0.0016 * context_diffs["context_player_form"]
            + 0.0014 * context_diffs["context_trend"]
        )
        delta = float(np.clip(delta, -0.20, 0.20))

        clipped_prob = float(np.clip(base_home_prob, 0.01, 0.99))
        base_logit = np.log(clipped_prob / (1 - clipped_prob))
        adjusted_home_prob = float(1.0 / (1.0 + np.exp(-(base_logit + delta * 4.8))))
        adjusted_home_prob = float(np.clip(adjusted_home_prob, 0.03, 0.97))

        adjusted_margin = float(
            base_margin + (delta * 17.0) + 0.05 * context_diffs["context_qb_availability"] + 0.03 * context_diffs["context_trend"]
        )

        return adjusted_home_prob, adjusted_margin, context_diffs, home_ctx, away_ctx

    def _factor_effect_for_home(self, feature_name: str, diff_value: float) -> bool:
        """True if the feature direction favors the home team."""
        if feature_name in {"diff_avg_points_allowed", "context_injury_impact"}:
            return diff_value < 0
        return diff_value > 0

    def _build_factor_detail(
        self,
        feature_name: str,
        home: str,
        away: str,
        diff_value: float,
        home_ctx: dict,
        away_ctx: dict,
    ) -> Dict[str, str]:
        h = self.team_features_df.loc[home]
        a = self.team_features_df.loc[away]

        if feature_name == "diff_elo_rating":
            if diff_value >= 0:
                phrasing = (
                    f"{home} ({h['elo_rating']:.0f}) carries a +{abs(diff_value):.0f} Elo edge "
                    f"over {away} ({a['elo_rating']:.0f})."
                )
            else:
                phrasing = (
                    f"{home} ({h['elo_rating']:.0f}) trails {away} ({a['elo_rating']:.0f}) "
                    f"by {abs(diff_value):.0f} Elo points."
                )
            return {
                "factor": "Elo Rating Advantage",
                "detail": phrasing,
            }

        if feature_name == "diff_avg_points_scored":
            home_rank = self._team_rank("avg_points_scored", home, ascending=False)
            away_rank = self._team_rank("avg_points_scored", away, ascending=False)
            return {
                "factor": "Scoring Form",
                "detail": (
                    f"{home} sits at {h['avg_points_scored']:.1f} PPG (#{home_rank}), "
                    f"while {away} is at {a['avg_points_scored']:.1f} PPG (#{away_rank})."
                ),
            }

        if feature_name == "diff_avg_points_allowed":
            home_rank = self._team_rank("avg_points_allowed", home, ascending=True)
            away_rank = self._team_rank("avg_points_allowed", away, ascending=True)
            return {
                "factor": "Defensive Resistance",
                "detail": (
                    f"{home} allows {h['avg_points_allowed']:.1f} PPG (#{home_rank} defense) "
                    f"vs {away} allowing {a['avg_points_allowed']:.1f} (#{away_rank})."
                ),
            }

        if feature_name == "diff_win_streak":
            return {
                "factor": "Momentum",
                "detail": f"Current streaks: {home} ({h['win_streak']:+.0f}) and {away} ({a['win_streak']:+.0f}).",
            }

        if feature_name == "diff_season_win_pct":
            return {
                "factor": "Season Trajectory",
                "detail": (
                    f"Season win rates stand at {home} {h['season_win_pct']:.3f} and "
                    f"{away} {a['season_win_pct']:.3f}."
                ),
            }

        if feature_name == "diff_avg_redzone_pct":
            return {
                "factor": "Red Zone Execution",
                "detail": (
                    f"Red-zone scoring: {home} {h['avg_redzone_pct']*100:.1f}% "
                    f"vs {away} {a['avg_redzone_pct']*100:.1f}%."
                ),
            }

        if feature_name == "diff_avg_sacks_made":
            return {
                "factor": "Pass-Rush Pressure",
                "detail": (
                    f"Sacks per game: {home} {h['avg_sacks_made']:.2f}, "
                    f"{away} {a['avg_sacks_made']:.2f}."
                ),
            }

        if feature_name == "diff_days_rest":
            return {
                "factor": "Rest Advantage",
                "detail": (
                    f"Rest days entering kickoff: {home} {h['days_rest']:.0f}, "
                    f"{away} {a['days_rest']:.0f}."
                ),
            }

        if feature_name == "diff_home_flag":
            return {
                "factor": "Home Field Advantage",
                "detail": f"Home teams win {self.home_win_rate*100:.1f}% of games in this dataset.",
            }

        if feature_name == "diff_avg_total_yards":
            return {
                "factor": "Yardage Edge",
                "detail": (
                    f"Recent yardage: {home} {h['avg_total_yards']:.1f} per game "
                    f"vs {away} {a['avg_total_yards']:.1f}."
                ),
            }

        if feature_name == "diff_avg_turnovers_forced":
            return {
                "factor": "Takeaway Pressure",
                "detail": (
                    f"Turnovers forced: {home} {h['avg_turnovers_forced']:.2f}/game, "
                    f"{away} {a['avg_turnovers_forced']:.2f}/game."
                ),
            }

        if feature_name == "context_injury_impact":
            return {
                "factor": "Injury Burden",
                "detail": (
                    f"Weekly injury load: {home} {home_ctx['injury_impact_score']:.1f} vs "
                    f"{away} {away_ctx['injury_impact_score']:.1f} (lower is better)."
                ),
            }

        if feature_name == "context_qb_availability":
            return {
                "factor": "Quarterback Availability",
                "detail": (
                    f"QB availability score: {home} {home_ctx['qb_availability_score']:.1f} vs "
                    f"{away} {away_ctx['qb_availability_score']:.1f}."
                ),
            }

        if feature_name == "context_oline_health":
            return {
                "factor": "Offensive Line Health",
                "detail": (
                    f"Line health score: {home} {home_ctx['offensive_line_health_score']:.1f}, "
                    f"{away} {away_ctx['offensive_line_health_score']:.1f}."
                ),
            }

        if feature_name == "context_player_form":
            return {
                "factor": "Star Player Form",
                "detail": (
                    f"Current player-form index: {home} {home_ctx['player_form_score']:.1f} vs "
                    f"{away} {away_ctx['player_form_score']:.1f}."
                ),
            }

        if feature_name == "context_trend":
            return {
                "factor": "Weekly Trend",
                "detail": (
                    f"Trend score this week: {home} {home_ctx['trend_score']:.1f} and "
                    f"{away} {away_ctx['trend_score']:.1f}."
                ),
            }

        return {
            "factor": "Matchup Differential",
            "detail": (
                f"{feature_name.replace('diff_', '').replace('context_', '').replace('_', ' ').title()} "
                f"shifts by {diff_value:+.2f} toward {home}."
            ),
        }

    def _build_key_factors(
        self,
        home: str,
        away: str,
        feature_values: Dict[str, float],
        home_win_prob: float,
        home_ctx: dict,
        away_ctx: dict,
    ) -> List[dict]:
        candidates = [
            "diff_elo_rating",
            "diff_avg_points_scored",
            "diff_avg_points_allowed",
            "diff_win_streak",
            "diff_season_win_pct",
            "diff_avg_redzone_pct",
            "diff_avg_sacks_made",
            "diff_avg_total_yards",
            "diff_avg_turnovers_forced",
            "context_injury_impact",
            "context_qb_availability",
            "context_oline_health",
            "context_player_form",
            "context_trend",
            "diff_home_flag",
        ]

        ranked = []
        for feature in candidates:
            if feature not in feature_values:
                continue

            raw_value = float(feature_values[feature])
            magnitude = abs(raw_value) / 100.0 if feature.startswith("context_") else abs(raw_value)
            model_weight = self.importance_map.get(feature, 0.018 if feature.startswith("context_") else 0.01)
            score = (0.2 + magnitude) * (0.05 + model_weight)
            ranked.append((score, feature))

        ranked.sort(reverse=True)
        top_features = [feature for _, feature in ranked[:5]]

        if top_features and "diff_home_flag" not in top_features:
            top_features[-1] = "diff_home_flag"
        if top_features and "context_injury_impact" not in top_features:
            top_features[0] = "context_injury_impact"

        predicted_home = home_win_prob >= 0.5
        factors = []
        for feature in top_features:
            diff_value = float(feature_values[feature])
            detail = self._build_factor_detail(feature, home, away, diff_value, home_ctx, away_ctx)
            favors_home = self._factor_effect_for_home(feature, diff_value)
            impact = "positive" if favors_home == predicted_home else "negative"
            factors.append({"factor": detail["factor"], "detail": detail["detail"], "impact": impact})

        return factors

    def _build_model_vector(self, home: str, away: str) -> Dict[str, float]:
        if home not in self.team_features_df.index or away not in self.team_features_df.index:
            raise ValueError("Unknown team abbreviation supplied.")

        home_features = self.team_features_df.loc[home].to_dict()
        away_features = self.team_features_df.loc[away].to_dict()

        home_features["home_flag"] = 1.0
        away_features["home_flag"] = 0.0

        model_features: Dict[str, float] = {}
        for feat in BASE_FEATURES:
            model_features[f"home_{feat}"] = float(home_features[feat])
            model_features[f"away_{feat}"] = float(away_features[feat])
            model_features[f"diff_{feat}"] = float(home_features[feat] - away_features[feat])

        return model_features

    def predict(self, home_team_abbr: str, away_team_abbr: str) -> dict:
        """Predict winner probabilities, scores, confidence, and matchup context."""
        home = home_team_abbr.upper().strip()
        away = away_team_abbr.upper().strip()

        if home == away:
            raise ValueError("Home and away teams must be different.")

        model_vector = self._build_model_vector(home, away)
        x = np.array([[model_vector[name] for name in self.feature_names]], dtype=float)
        x_scaled = self.scaler.transform(x)

        classes = list(self.classifier.classes_)
        home_class_idx = classes.index(1)
        base_home_prob = float(self.classifier.predict_proba(x_scaled)[0, home_class_idx])
        base_margin = float(self.regressor.predict(x_scaled)[0])

        home_win_prob, raw_margin, context_diffs, home_ctx, away_ctx = self._apply_weekly_adjustments(
            home=home,
            away=away,
            base_home_prob=base_home_prob,
            base_margin=base_margin,
        )
        away_win_prob = float(1.0 - home_win_prob)

        if home_win_prob >= 0.5 and raw_margin < 0:
            raw_margin = abs(raw_margin) * 0.55
        elif home_win_prob < 0.5 and raw_margin > 0:
            raw_margin = -abs(raw_margin) * 0.55

        home_avg = float(self.team_features_df.loc[home, "avg_points_scored"])
        away_avg = float(self.team_features_df.loc[away, "avg_points_scored"])
        base_points = (home_avg + away_avg) / 2.0

        predicted_home_score = int(max(0, round(base_points + raw_margin / 2.0)))
        predicted_away_score = int(max(0, round(base_points - raw_margin / 2.0)))

        if predicted_home_score == predicted_away_score:
            if home_win_prob >= 0.5:
                predicted_home_score += 1
            else:
                predicted_away_score += 1

        predicted_margin = int(predicted_home_score - predicted_away_score)

        max_prob = max(home_win_prob, away_win_prob)
        if max_prob > 0.70:
            confidence = "HIGH"
        elif max_prob >= 0.55:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        combined_feature_values = {**model_vector, **context_diffs}
        key_factors = self._build_key_factors(
            home=home,
            away=away,
            feature_values=combined_feature_values,
            home_win_prob=home_win_prob,
            home_ctx=home_ctx,
            away_ctx=away_ctx,
        )

        h2h_key = "_".join(sorted([home, away]))
        h2h_record = self.head_to_head.get(
            h2h_key,
            {
                "wins": {home: 0, away: 0},
                "last_5": [],
            },
        )

        home_wins = int(h2h_record["wins"].get(home, 0))
        away_wins = int(h2h_record["wins"].get(away, 0))
        last_5 = h2h_record.get("last_5", [])[-5:]

        predicted_winner = home if home_win_prob >= 0.5 else away
        analysis_summary = (
            f"{predicted_winner} projects as the edge side at {max_prob*100:.1f}% "
            f"after weighting team form, injuries, and weekly availability."
        )

        return {
            "home_team": home,
            "away_team": away,
            "home_team_name": self.team_name_map.get(home, home),
            "away_team_name": self.team_name_map.get(away, away),
            "home_win_probability": round(home_win_prob, 4),
            "away_win_probability": round(away_win_prob, 4),
            "predicted_home_score": predicted_home_score,
            "predicted_away_score": predicted_away_score,
            "predicted_margin": predicted_margin,
            "confidence": confidence,
            "analysis_summary": analysis_summary,
            "key_factors": key_factors,
            "weekly_context": {
                "meta": self.context_meta,
                "home": home_ctx,
                "away": away_ctx,
            },
            "roster_snapshot": {
                "meta": self.roster_meta,
                "home": self._roster_snapshot(home),
                "away": self._roster_snapshot(away),
            },
            "head_to_head": {
                "home_wins": home_wins,
                "away_wins": away_wins,
                "last_5": last_5,
            },
        }
