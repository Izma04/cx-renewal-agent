"""
Streamlit Dashboard: Visual monitoring UI for the CX Renewal Agent.
Displays customer health, churn risk scores, and agent actions.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="CX Renewal Agent", page_icon="🔄", layout="wide")

st.title("🔄 CX Renewal Agent Dashboard")
st.markdown("*Agentic AI for Customer Success — Monitor · Decide · Act*")

# Load data
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_customers.csv")

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Run `python data/generate_data.py` first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Sidebar filters
st.sidebar.header("Filters")
industries = st.sidebar.multiselect("Industry", df["industry"].unique(), default=df["industry"].unique())
tiers = st.sidebar.multiselect("Tier", df["tier"].unique(), default=df["tier"].unique())
max_renewal_days = st.sidebar.slider("Max days to renewal", 7, 365, 90)

filtered = df[
    (df["industry"].isin(industries))
    & (df["tier"].isin(tiers))
    & (df["days_to_renewal"] <= max_renewal_days)
]

# KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", len(filtered))
col2.metric("Avg Churn Rate", f"{filtered['churned'].mean():.1%}")
col3.metric("Avg NPS", f"{filtered['nps_score'].mean():.1f}")
col4.metric("Avg Usage", f"{filtered['usage_frequency'].mean():.0f}%")

st.divider()

# At-risk customers table
st.subheader("⚠️ At-Risk Customers (Declining Usage + Low NPS)")

at_risk = filtered[
    (filtered["usage_trend_3m_pct"] < -15) | (filtered["nps_score"] < 5)
].sort_values("nps_score", ascending=True)

if len(at_risk) > 0:
    display_cols = [
        "customer_id", "company_name", "industry", "tier",
        "usage_frequency", "usage_trend_3m_pct", "nps_score",
        "support_tickets_30d", "days_to_renewal",
    ]
    st.dataframe(
        at_risk[display_cols].head(20),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Showing top 20 of {len(at_risk)} at-risk customers")
else:
    st.success("No at-risk customers match current filters.")

st.divider()

# Distribution charts
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("NPS Distribution")
    st.bar_chart(
        filtered["nps_score"].round(0).value_counts().sort_index(),
        use_container_width=True,
    )

with col_right:
    st.subheader("Usage Trend (3-Month)")
    st.bar_chart(
        pd.cut(filtered["usage_trend_3m_pct"], bins=10).value_counts().sort_index(),
        use_container_width=True,
    )

# Churn by segment
st.subheader("Churn Rate by Segment")
col_a, col_b = st.columns(2)

with col_a:
    by_industry = filtered.groupby("industry")["churned"].mean().sort_values(ascending=False)
    st.bar_chart(by_industry, use_container_width=True)
    st.caption("By Industry")

with col_b:
    by_tier = filtered.groupby("tier")["churned"].mean().sort_values(ascending=False)
    st.bar_chart(by_tier, use_container_width=True)
    st.caption("By Tier")

# Footer
st.divider()
st.markdown(
    "*Built as a portfolio project demonstrating agentic AI for Customer Experience. "
    "Connect the API (`uvicorn src/api:app`) to run the full Monitor → Decide → Act loop.*"
)
