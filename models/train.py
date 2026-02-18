"""Train GridIron Oracle classification and regression models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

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


def build_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model feature columns in deterministic order."""
    cols = [f"home_{f}" for f in BASE_FEATURES] + [f"away_{f}" for f in BASE_FEATURES] + [
        f"diff_{f}" for f in BASE_FEATURES
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    return cols


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute standard classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def extract_feature_importance(model, feature_names: list[str], top_n: int = 20) -> list[dict]:
    """Extract top-N importances from tree or linear models."""
    if hasattr(model, "feature_importances_"):
        raw_importance = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_importance = np.abs(np.asarray(model.coef_).ravel())
    else:
        raw_importance = np.zeros(len(feature_names), dtype=float)

    if raw_importance.sum() > 0:
        norm_importance = raw_importance / raw_importance.sum()
    else:
        norm_importance = raw_importance

    sorted_idx = np.argsort(norm_importance)[::-1][:top_n]
    return [
        {"feature": feature_names[idx], "importance": float(norm_importance[idx])} for idx in sorted_idx
    ]


def main() -> None:
    """Train, compare, and save GridIron Oracle models."""
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "processed" / "historical_games.csv"
    save_dir = root / "models" / "saved"
    save_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    feature_cols = build_feature_columns(df)

    train_df = df[df["season"].between(2018, 2022)].copy()
    val_df = df[df["season"] == 2023].copy()
    test_df = df[df["season"] == 2024].copy()

    x_train = train_df[feature_cols].astype(float).values
    x_val = val_df[feature_cols].astype(float).values
    x_test = test_df[feature_cols].astype(float).values

    y_train_cls = train_df["home_win"].astype(int).values
    y_val_cls = val_df["home_win"].astype(int).values
    y_test_cls = test_df["home_win"].astype(int).values

    y_train_reg = train_df["score_margin"].astype(float).values
    y_test_reg = test_df["score_margin"].astype(float).values

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=600, C=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=7,
            min_samples_leaf=3,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=280,
            learning_rate=0.04,
            max_depth=3,
            subsample=0.9,
            random_state=42,
        ),
    }

    cls_results = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(x_train_scaled, y_train_cls)
        fitted_models[name] = model

        test_pred = model.predict(x_test_scaled)
        test_proba = model.predict_proba(x_test_scaled)[:, 1]
        val_pred = model.predict(x_val_scaled)
        val_proba = model.predict_proba(x_val_scaled)[:, 1]

        cls_results[name] = {
            "validation": classification_metrics(y_val_cls, val_pred, val_proba),
            "test": classification_metrics(y_test_cls, test_pred, test_proba),
        }

    best_model_name = max(cls_results, key=lambda n: cls_results[n]["test"]["accuracy"])
    best_classifier = fitted_models[best_model_name]

    regressor = GradientBoostingRegressor(
        n_estimators=320,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )
    regressor.fit(x_train_scaled, y_train_reg)
    reg_pred = regressor.predict(x_test_scaled)

    regression_metrics = {
        "mae": float(mean_absolute_error(y_test_reg, reg_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test_reg, reg_pred))),
        "r2": float(r2_score(y_test_reg, reg_pred)),
    }

    top_feature_importance = extract_feature_importance(best_classifier, feature_cols, top_n=20)

    joblib.dump(best_classifier, save_dir / "classifier.pkl")
    joblib.dump(regressor, save_dir / "regressor.pkl")
    joblib.dump(scaler, save_dir / "scaler.pkl")

    with (save_dir / "feature_names.json").open("w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    with (save_dir / "feature_importance.json").open("w", encoding="utf-8") as f:
        json.dump(top_feature_importance, f, indent=2)

    training_summary = {
        "splits": {
            "train_seasons": [2018, 2019, 2020, 2021, 2022],
            "validation_seasons": [2023],
            "test_seasons": [2024],
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "classification": cls_results,
        "best_classifier": best_model_name,
        "regression": regression_metrics,
        "top_feature_importance": top_feature_importance,
    }

    with (save_dir / "training_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    print("╔══════════════════════════════════════════════════╗")
    print("║           GridIron Oracle — Training Report     ║")
    print("╠══════════════════════════════════════════════════╣")
    print("║ Classification (Win/Loss Prediction):           ║")
    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        acc_pct = 100 * cls_results[name]["test"]["accuracy"]
        marker = "  ← BEST" if name == best_model_name else ""
        print(f"║   {name:<20} {acc_pct:>5.1f}% accuracy{marker:<11}║")
    print("║                                                  ║")
    print("║ Regression (Score Margin):                      ║")
    print(f"║   Gradient Boosting:    MAE = {regression_metrics['mae']:.2f} points        ║")
    print("║                                                  ║")
    print("║ Models saved to models/saved/                   ║")
    print("╚══════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
