# %% [markdown]
# # CX Renewal Agent — Exploratory Data Analysis
# Analyzing synthetic customer health signals to understand churn drivers.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")

df = pd.read_csv("data/synthetic_customers.csv")
print(f"Dataset: {len(df)} customers, {df['churned'].mean():.1%} churn rate")

# %% [markdown]
# ## Feature Distributions by Churn Status

# %%
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
features = [
    "usage_frequency", "usage_trend_3m_pct", "support_tickets_30d",
    "nps_score", "feature_adoption_pct", "days_to_renewal",
    "login_frequency_7d", "avg_session_minutes", "months_as_customer",
]

for ax, feat in zip(axes.flat, features):
    for label, group in df.groupby("churned"):
        ax.hist(group[feat], bins=30, alpha=0.6, label=f"{'Churned' if label else 'Retained'}")
    ax.set_title(feat.replace("_", " ").title(), fontsize=10)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("assets/feature_distributions.png", dpi=150)
plt.show()

# %% [markdown]
# ## Correlation Matrix

# %%
corr = df[features + ["churned"]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Feature Correlations with Churn")
plt.tight_layout()
plt.savefig("assets/correlation_matrix.png", dpi=150)
plt.show()

# %% [markdown]
# ## Churn Rate by Segment

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, col in zip(axes, ["industry", "tier", "product"]):
    rates = df.groupby(col)["churned"].mean().sort_values(ascending=False)
    rates.plot.bar(ax=ax, color="#2E75B6")
    ax.set_title(f"Churn Rate by {col.title()}")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, 0.4)
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("assets/churn_by_segment.png", dpi=150)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - NPS score and login frequency are the strongest churn predictors
# - Usage trend over 3 months is a leading indicator
# - Churn is relatively uniform across industries/tiers (synthetic data limitation)
