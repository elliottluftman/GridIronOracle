"""Evaluate saved GridIron Oracle models and export dashboard metrics."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve


def finite_float(value: float, fallback: float = 0.0) -> float:
    """Return a finite float, using fallback for inf/nan."""
    v = float(value)
    return v if np.isfinite(v) else float(fallback)


def main() -> None:
    """Generate evaluation artifacts from the saved model bundle."""
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "processed" / "historical_games.csv"
    save_dir = root / "models" / "saved"

    df = pd.read_csv(data_path)

    with (save_dir / "feature_names.json").open("r", encoding="utf-8") as f:
        feature_names = json.load(f)

    with (save_dir / "training_metrics.json").open("r", encoding="utf-8") as f:
        training_metrics = json.load(f)

    with (save_dir / "feature_importance.json").open("r", encoding="utf-8") as f:
        feature_importance = json.load(f)

    test_df = df[df["season"] == 2024].copy()
    x_test = test_df[feature_names].astype(float).values
    y_test = test_df["home_win"].astype(int).values

    scaler = joblib.load(save_dir / "scaler.pkl")
    classifier = joblib.load(save_dir / "classifier.pkl")
    regressor = joblib.load(save_dir / "regressor.pkl")

    x_test_scaled = scaler.transform(x_test)

    y_pred = classifier.predict(x_test_scaled)
    y_proba = classifier.predict_proba(x_test_scaled)[:, 1]
    reg_pred = regressor.predict(x_test_scaled)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    week_accuracy = (
        test_df.assign(pred=y_pred, correct=(y_pred == test_df["home_win"].values).astype(int))
        .groupby("week", as_index=False)
        .agg(accuracy=("correct", "mean"), games=("correct", "size"))
    )

    frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy="uniform")

    model_comparison = []
    for model_name, result in training_metrics["classification"].items():
        test_metrics = result["test"]
        model_comparison.append(
            {
                "model": model_name,
                "accuracy": float(test_metrics["accuracy"]),
                "roc_auc": float(test_metrics["roc_auc"]),
                "f1": float(test_metrics["f1"]),
                "selected": model_name == training_metrics["best_classifier"],
            }
        )

    eval_metrics = {
        "overview": {
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "best_classifier": training_metrics["best_classifier"],
            "train_games": int(training_metrics["splits"]["train_rows"]),
            "validation_games": int(training_metrics["splits"]["validation_rows"]),
            "test_games": int(training_metrics["splits"]["test_rows"]),
        },
        "model_comparison": model_comparison,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "roc_curve": {
            "fpr": [finite_float(x, fallback=0.0) for x in fpr],
            "tpr": [finite_float(x, fallback=0.0) for x in tpr],
            "thresholds": [finite_float(x, fallback=1.0) for x in thresholds],
        },
        "per_week_accuracy": [
            {"week": int(row["week"]), "accuracy": float(row["accuracy"]), "games": int(row["games"])}
            for _, row in week_accuracy.iterrows()
        ],
        "calibration": {
            "mean_predicted_value": [finite_float(x, fallback=0.0) for x in mean_pred],
            "fraction_of_positives": [finite_float(x, fallback=0.0) for x in frac_pos],
        },
        "feature_importance": feature_importance[:15],
        "regression": {
            "mae": float(np.mean(np.abs(reg_pred - test_df["score_margin"].values))),
            "rmse": float(np.sqrt(np.mean((reg_pred - test_df["score_margin"].values) ** 2))),
        },
    }

    with (save_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2)

    print(f"Saved evaluation metrics to: {save_dir / 'eval_metrics.json'}")


if __name__ == "__main__":
    main()
