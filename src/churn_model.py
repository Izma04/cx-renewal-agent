"""
Churn Prediction Model: XGBoost classifier for customer churn risk scoring.
Part of the DECIDE stage — scores customers before the LLM reasoning layer.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
import joblib
import json
import os

from monitor import HealthMonitor


FEATURE_COLS = [
    "usage_frequency", "usage_trend_3m_pct", "support_tickets_30d",
    "nps_score", "feature_adoption_pct", "days_to_renewal",
    "login_frequency_7d", "avg_session_minutes", "months_as_customer",
]

MODEL_PATH = "models/churn_model.json"


def train_model(data_path: str = "data/synthetic_customers.csv") -> dict:
    """Train XGBoost churn model and return performance metrics."""

    monitor = HealthMonitor(data_path)
    X, y = monitor.get_all_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "auc_roc": round(roc_auc_score(y_test, y_prob), 4),
    }

    # Feature importance
    importance = dict(zip(FEATURE_COLS, model.feature_importances_.round(4).tolist()))
    metrics["feature_importance"] = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)
    )

    # Save model
    os.makedirs("models", exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"\nMetrics: {json.dumps(metrics, indent=2)}")

    return metrics


class ChurnPredictor:
    """Load trained model and score individual customers."""

    def __init__(self, model_path: str = MODEL_PATH):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)

    def predict_risk(self, features: pd.DataFrame) -> float:
        """Return churn probability (0.0 to 1.0) for a customer."""
        prob = self.model.predict_proba(features[FEATURE_COLS])[:, 1]
        return float(prob[0])

    def predict_batch(self, features: pd.DataFrame) -> np.ndarray:
        """Score churn risk for multiple customers."""
        return self.model.predict_proba(features[FEATURE_COLS])[:, 1]


if __name__ == "__main__":
    # Generate data first if it doesn't exist
    if not os.path.exists("data/synthetic_customers.csv"):
        print("Generating synthetic data...")
        os.system("python data/generate_data.py")

    metrics = train_model()
    print(f"\n✓ Model trained — Precision: {metrics['precision']}, AUC-ROC: {metrics['auc_roc']}")
