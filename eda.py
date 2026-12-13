"""Exploratory Data Analysis for the Telco churn dataset.

Run:  python eda.py
Prints the key findings and saves plots to screenshots/eda_*.png
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
os.makedirs("screenshots", exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH).drop("customerID", axis=1)

# ---------------------------------------------------------------- data quality
print("=== Data quality ===")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing = df.isna().sum()
print("Missing values after numeric conversion:")
print(missing[missing > 0].to_string() if missing.any() else "none")
blank = df[df["TotalCharges"].isna()]
print(f"-> {len(blank)} blank TotalCharges rows; their tenure values: {sorted(int(v) for v in blank['tenure'].unique())}")
print("   (all brand-new customers who have not been billed yet, so they are dropped)")
df = df.dropna().reset_index(drop=True)
df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

# --------------------------------------------------------------- class balance
rate = df["ChurnFlag"].mean()
print("\n=== Class balance ===")
print(f"Churn rate: {rate*100:.1f}%  ->  a model that always predicts 'stay' scores {(1-rate)*100:.1f}% accuracy")

fig, ax = plt.subplots(figsize=(5, 4))
df["Churn"].value_counts().plot.bar(ax=ax, color=["#4C78A8", "#E45756"], rot=0)
ax.set_title("Churn distribution (imbalanced)")
ax.set_ylabel("Customers")
fig.tight_layout()
fig.savefig("screenshots/eda_churn_distribution.png", dpi=150)
plt.close(fig)

# ----------------------------------------------------- churn rate by category
print("\n=== Churn rate by category (%) ===")
for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
    rates = (df.groupby(col)["ChurnFlag"].mean() * 100).round(1).sort_values(ascending=False)
    print(f"{col}: " + ", ".join(f"{k} {v}%" for k, v in rates.items()))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
    rates = (df.groupby(col)["ChurnFlag"].mean() * 100).sort_values(ascending=False)
    sns.barplot(x=rates.index, y=rates.values, ax=ax, color="#4C78A8")
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig("screenshots/eda_churn_by_category.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------- numeric distributions
print("\n=== Numeric features, median by churn ===")
print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].median().round(1).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, palette=["#4C78A8", "#E45756"])
    ax.set_title(f"{col} by churn")
fig.tight_layout()
fig.savefig("screenshots/eda_numeric_distributions.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- correlations
numeric = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]]
corr = numeric.corr()
print("\n=== Correlation with churn ===")
print(corr["ChurnFlag"].drop("ChurnFlag").round(2).to_string())

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation heatmap (numeric features)")
fig.tight_layout()
fig.savefig("screenshots/eda_correlation.png", dpi=150)
plt.close(fig)

print("\nSaved plots: screenshots/eda_*.png")
