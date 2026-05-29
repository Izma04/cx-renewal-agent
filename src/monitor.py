"""
Monitor: Ingest and preprocess customer health signals.
First stage of the Monitor → Decide → Act agent loop.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class CustomerHealth:
    """Structured representation of a single customer's health signals."""
    customer_id: str
    company_name: str
    industry: str
    tier: str
    product: str
    usage_frequency: float
    usage_trend_3m_pct: float
    support_tickets_30d: int
    nps_score: float
    feature_adoption_pct: float
    days_to_renewal: int
    login_frequency_7d: int
    avg_session_minutes: float
    months_as_customer: int

    @property
    def renewal_urgency(self) -> str:
        if self.days_to_renewal <= 30:
            return "critical"
        elif self.days_to_renewal <= 60:
            return "high"
        elif self.days_to_renewal <= 90:
            return "medium"
        return "low"

    @property
    def engagement_status(self) -> str:
        if self.usage_trend_3m_pct < -20:
            return "declining"
        elif self.usage_trend_3m_pct > 10:
            return "growing"
        return "stable"

    def to_context_string(self) -> str:
        """Format customer data as context for the LLM reasoning layer."""
        return (
            f"Customer: {self.company_name} ({self.customer_id})\n"
            f"Industry: {self.industry} | Tier: {self.tier} | Product: {self.product}\n"
            f"Tenure: {self.months_as_customer} months\n"
            f"Usage: {self.usage_frequency:.0f}/100 (trend: {self.usage_trend_3m_pct:+.1f}% over 3 months)\n"
            f"Support tickets (30d): {self.support_tickets_30d}\n"
            f"NPS: {self.nps_score:.1f}/10\n"
            f"Feature adoption: {self.feature_adoption_pct:.0f}%\n"
            f"Logins (7d): {self.login_frequency_7d} | Avg session: {self.avg_session_minutes:.0f} min\n"
            f"Days to renewal: {self.days_to_renewal} ({self.renewal_urgency} urgency)\n"
            f"Engagement: {self.engagement_status}"
        )


class HealthMonitor:
    """Monitors customer health signals from the data source."""

    def __init__(self, data_path: str = "data/synthetic_customers.csv"):
        self.df = pd.read_csv(data_path)
        self._feature_cols = [
            "usage_frequency", "usage_trend_3m_pct", "support_tickets_30d",
            "nps_score", "feature_adoption_pct", "days_to_renewal",
            "login_frequency_7d", "avg_session_minutes", "months_as_customer",
        ]

    def get_customer(self, customer_id: str) -> Optional[CustomerHealth]:
        """Retrieve health signals for a single customer."""
        row = self.df[self.df["customer_id"] == customer_id]
        if row.empty:
            return None
        return self._row_to_health(row.iloc[0])

    def get_at_risk_customers(self, churn_threshold: float = 0.65) -> list[CustomerHealth]:
        """Return customers whose predicted churn risk exceeds threshold."""
        # This will be scored by the churn model in the full pipeline
        # For now, flag based on heuristic signals
        at_risk = self.df[
            (self.df["usage_trend_3m_pct"] < -15) |
            (self.df["nps_score"] < 5) |
            (self.df["days_to_renewal"] < 60)
        ]
        return [self._row_to_health(row) for _, row in at_risk.iterrows()]

    def get_features_for_model(self, customer_id: str) -> Optional[pd.DataFrame]:
        """Extract feature vector for the churn prediction model."""
        row = self.df[self.df["customer_id"] == customer_id]
        if row.empty:
            return None
        return row[self._feature_cols]

    def get_all_features(self) -> tuple[pd.DataFrame, pd.Series]:
        """Return features and labels for model training."""
        X = self.df[self._feature_cols]
        y = self.df["churned"]
        return X, y

    def _row_to_health(self, row: pd.Series) -> CustomerHealth:
        return CustomerHealth(
            customer_id=row["customer_id"],
            company_name=row["company_name"],
            industry=row["industry"],
            tier=row["tier"],
            product=row["product"],
            usage_frequency=row["usage_frequency"],
            usage_trend_3m_pct=row["usage_trend_3m_pct"],
            support_tickets_30d=int(row["support_tickets_30d"]),
            nps_score=row["nps_score"],
            feature_adoption_pct=row["feature_adoption_pct"],
            days_to_renewal=int(row["days_to_renewal"]),
            login_frequency_7d=int(row["login_frequency_7d"]),
            avg_session_minutes=row["avg_session_minutes"],
            months_as_customer=int(row["months_as_customer"]),
        )
