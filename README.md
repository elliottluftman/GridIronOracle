# 🏈 GridIron Oracle — NFL Game Outcome Predictor

A machine learning system that predicts NFL game outcomes and score margins using synthetic-but-realistic historical data, rolling team features, Elo ratings, and weekly context adjustments.

## Features

- Win probability prediction for any NFL matchup
- Predicted final scores and margin
- Top 5 key factors in sports-analyst language
- Weekly context weighting (injuries, QB availability, line health, player form, trend)
- Head-to-head history for every team pair
- Model transparency dashboard (comparison table, confusion matrix, feature importance, regression error)
- Precomputed data + pretrained models included, so the app runs immediately

## Project Structure

```text
GridIronOracle/
├── README.md
├── requirements.txt
├── .gitignore
├── run.py
├── data/
│   ├── collect_data.py
│   ├── feature_engineering.py
│   ├── weekly_update.py
│   ├── sync_real_nfl_data.py
│   ├── processed/
│   │   ├── team_features.csv
│   │   ├── historical_games.csv
│   │   ├── head_to_head.json
│   │   ├── team_context.json
│   │   └── team_rosters.json
│   ├── external/
│   │   ├── roster_weekly_2025.csv
│   │   ├── depth_charts_2025.csv
│   │   ├── stats_player_week_2025.csv
│   │   └── stats_team_week_2025.csv
│   ├── weekly_inputs/
│   │   ├── injuries_template.csv
│   │   ├── player_form_template.csv
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
├── models/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── saved/
│       ├── classifier.pkl
│       ├── regressor.pkl
│       ├── scaler.pkl
│       ├── feature_names.json
│       └── eval_metrics.json
├── web/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── style.css
│       ├── app.js
│       └── teams.json
└── notebooks/
    └── exploration.ipynb
```

## Quick Start

```bash
git clone https://github.com/elliottluftman/GridIronOracle.git
cd GridIronOracle
python3 -m pip install -r requirements.txt
python run.py
```

Open: `http://localhost:5002`

## Retrain / Rebuild Artifacts

```bash
python data/collect_data.py
python data/feature_engineering.py
python data/weekly_update.py --season 2024 --week 18
python models/train.py
python models/evaluate.py
```

## Weekly Update Workflow

Use this every new NFL week:

1. Copy `data/weekly_inputs/injuries_template.csv` to `data/weekly_inputs/injuries.csv` and fill team injury statuses.
2. Copy `data/weekly_inputs/player_form_template.csv` to `data/weekly_inputs/player_form.csv` and fill form/trend scores.
3. Run:

```bash
python data/weekly_update.py --season 2026 --week 1
```

This updates `data/processed/team_context.json`, and the dashboard/API will use the new context immediately after app restart.

## Real Roster Sync (All 32 Teams)

To replace synthetic roster context with real team data for every team:

```bash
python3 data/sync_real_nfl_data.py --season 2025 --refresh
```

This will:

- Download live nflverse datasets (weekly rosters, depth charts, player stats, team stats)
- Build `data/processed/team_rosters.json` for all 32 teams
- Generate `data/weekly_inputs/injuries.csv` and `data/weekly_inputs/player_form.csv`
- Recompute `data/processed/team_context.json`

After running, restart the app (`python run.py`) and predictions will use the synced roster/context data.

## Model Performance (Current Pretrained Bundle)

- Train split: seasons 2018-2022 (1,360 games)
- Validation split: season 2023 (272 games)
- Test split: season 2024 (272 games)

| Model | Accuracy | ROC-AUC | F1 Score |
|-------|----------|---------|----------|
| **Logistic Regression (selected)** | **70.2%** | **0.802** | **0.758** |
| Random Forest | 69.9% | 0.772 | 0.752 |
| Gradient Boosting | 65.4% | 0.741 | 0.719 |

Regression (score margin):
- MAE: 10.00 points
- RMSE: 12.83 points

## Data Notes

Synthetic regular-season data is generated for 2018-2024 (1,904 games total), with:

- Team-specific strength profiles that drift by season
- Home-field advantage (~58% home win rate in the generated set)
- Divisional games modeled as tighter contests
- Realistic score and stat distributions (yards, turnovers, sacks, red zone, third down, TOP, penalties)

## Tech Stack

- ML: scikit-learn, pandas, numpy, joblib
- Backend: Flask, Flask-CORS
- Frontend: HTML, CSS, JavaScript, Chart.js
- Weekly context engine: injury/player-form aggregator (`data/weekly_update.py`)
- Data sources: nflverse public releases (weekly rosters, depth charts, team/player stats)

## Future Improvements

- Weather and stadium context
- Betting line and market movement features
- Automated data fetch adapters for injury and player feeds
- Weekly rolling retraining with model drift monitoring
