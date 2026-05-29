"""
Generate synthetic customer health dataset for CX Renewal Agent.
Simulates enterprise B2B customer signals with realistic churn patterns.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

N_CUSTOMERS = 10000
INDUSTRIES = ["Technology", "Healthcare", "Financial Services", "Retail", "Manufacturing"]
TIERS = ["Enterprise", "Mid-Market", "Growth"]
PRODUCTS = ["Platform Pro", "Platform Core", "Analytics Suite", "Security Module"]


def generate_customers(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """Generate synthetic customer health records with churn labels."""

    n_churned = int(n * 0.25)
    n_healthy = n - n_churned
    labels = np.array([0] * n_healthy + [1] * n_churned)
    np.random.shuffle(labels)

    customers = []
    for i in range(n):
        churned = labels[i]
        industry = np.random.choice(INDUSTRIES)
        tier = np.random.choice(TIERS, p=[0.2, 0.45, 0.35])
        product = np.random.choice(PRODUCTS)

        # Overlapping distributions — churned customers skew worse but not perfectly separable
        if churned:
            usage_frequency = np.clip(np.random.normal(40, 20), 0, 100)
            support_tickets_30d = np.random.poisson(lam=4)
            nps_score = np.clip(np.random.normal(4.5, 2), 0, 10)
            feature_adoption_pct = np.clip(np.random.normal(30, 20), 0, 100)
            login_frequency_7d = np.random.poisson(lam=3)
            avg_session_minutes = np.clip(np.random.exponential(10), 1, 120)
            usage_trend_3m = np.random.normal(-18, 15)
        else:
            usage_frequency = np.clip(np.random.normal(65, 18), 0, 100)
            support_tickets_30d = np.random.poisson(lam=2)
            nps_score = np.clip(np.random.normal(7, 1.5), 0, 10)
            feature_adoption_pct = np.clip(np.random.normal(55, 20), 0, 100)
            login_frequency_7d = np.random.poisson(lam=6)
            avg_session_minutes = np.clip(np.random.exponential(18), 1, 120)
            usage_trend_3m = np.random.normal(3, 14)

        days_to_renewal = np.random.randint(7, 365)
        months_as_customer = np.random.randint(3, 72)

        customers.append({
            "customer_id": f"CUST-{i+1:05d}",
            "company_name": f"Company_{i+1}",
            "industry": industry,
            "tier": tier,
            "product": product,
            "usage_frequency": round(usage_frequency, 1),
            "usage_trend_3m_pct": round(usage_trend_3m, 1),
            "support_tickets_30d": support_tickets_30d,
            "nps_score": round(nps_score, 1),
            "feature_adoption_pct": round(feature_adoption_pct, 1),
            "days_to_renewal": days_to_renewal,
            "login_frequency_7d": login_frequency_7d,
            "avg_session_minutes": round(avg_session_minutes, 1),
            "months_as_customer": months_as_customer,
            "churned": churned,
        })

    return pd.DataFrame(customers)


if __name__ == "__main__":
    df = generate_customers()
    df.to_csv("data/synthetic_customers.csv", index=False)
    print(f"Generated {len(df)} customer records")
    print(f"Churn rate: {df['churned'].mean():.1%}")
    print(f"\nFeature summary:")
    print(df.describe().round(2))
