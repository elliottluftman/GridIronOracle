"""Flask app for GridIron Oracle dashboard."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.predict import GamePredictor


predictor_instance: GamePredictor | None = None


def sanitize_json_value(value):
    """Recursively convert NaN/Infinity values to JSON-safe values."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_json_value(item) for key, item in value.items()}
    return value


def get_predictor() -> GamePredictor:
    """Lazily instantiate predictor."""
    global predictor_instance
    if predictor_instance is None:
        predictor_instance = GamePredictor()
    return predictor_instance


def create_app() -> Flask:
    """Flask application factory."""
    app = Flask(
        __name__,
        template_folder=str(ROOT / "web" / "templates"),
        static_folder=str(ROOT / "web" / "static"),
        static_url_path="/static",
    )
    CORS(app)

    def asset_version() -> int:
        """Build a simple cache-busting version from static/template mtimes."""
        candidates = [
            ROOT / "web" / "static" / "app.js",
            ROOT / "web" / "static" / "style.css",
            ROOT / "web" / "templates" / "index.html",
        ]
        mtimes = [int(path.stat().st_mtime) for path in candidates if path.exists()]
        return max(mtimes) if mtimes else 1

    @app.get("/")
    def index():
        return render_template("index.html", asset_version=asset_version())

    @app.get("/api/teams")
    def api_teams():
        teams_path = ROOT / "web" / "static" / "teams.json"
        with teams_path.open("r", encoding="utf-8") as f:
            teams = json.load(f)
        return jsonify(teams)

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        home = str(payload.get("home", "")).upper().strip()
        away = str(payload.get("away", "")).upper().strip()

        if not home or not away:
            return jsonify({"error": "Both home and away teams are required."}), 400

        if home == away:
            return jsonify({"error": "Home and away teams must be different."}), 400

        try:
            result = get_predictor().predict(home, away)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError:
            return (
                jsonify(
                    {
                        "error": "Model assets not found. Run data/feature engineering/training scripts first.",
                    }
                ),
                500,
            )

        return jsonify(result)

    @app.get("/api/performance")
    def api_performance():
        metrics_path = ROOT / "models" / "saved" / "eval_metrics.json"
        if not metrics_path.exists():
            return jsonify({"error": "Evaluation metrics unavailable. Run models/evaluate.py first."}), 500

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        return jsonify(sanitize_json_value(metrics))

    @app.get("/api/context")
    def api_context():
        context_path = ROOT / "data" / "processed" / "team_context.json"
        if not context_path.exists():
            return jsonify({"error": "Weekly context unavailable. Run data/weekly_update.py first."}), 500

        with context_path.open("r", encoding="utf-8") as f:
            context = json.load(f)
        return jsonify(context)

    @app.get("/api/rosters")
    def api_rosters():
        rosters_path = ROOT / "data" / "processed" / "team_rosters.json"
        if not rosters_path.exists():
            return jsonify({"error": "Team rosters unavailable. Run data/sync_real_nfl_data.py first."}), 500

        with rosters_path.open("r", encoding="utf-8") as f:
            rosters = json.load(f)
        return jsonify(rosters)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5002, debug=True)
