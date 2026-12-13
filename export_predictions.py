"""
export_predictions.py
Loads the trained churn model, runs predictions on the full dataset,
and saves a CSV that Power BI can use directly.
"""

import pandas as pd
import joblib

# 1. Load raw data
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Keep a copy of customerID for reference in Power BI
customer_ids = df["customerID"]

# 2. Prepare features exactly like training (drop ID, fix TotalCharges)
X = df.drop("customerID", axis=1)
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

# Keep original Churn column (actual outcome) for comparison in Power BI
actual_churn = X["Churn"]
X = X.drop("Churn", axis=1)

# Drop rows where TotalCharges couldn't be parsed (same as training)
valid_rows = X["TotalCharges"].notna()
X = X[valid_rows]
customer_ids = customer_ids[valid_rows]
actual_churn = actual_churn[valid_rows]

# 3. Load trained model pipeline
model = joblib.load("models/churn_model.pkl")

# 4. Predict churn probability + label
churn_proba = model.predict_proba(X)[:, 1]
churn_pred = model.predict(X)

# 5. Build final export dataframe
output = X.copy()
output.insert(0, "customerID", customer_ids)
output["Actual_Churn"] = actual_churn
output["Predicted_Churn"] = ["Yes" if p == 1 else "No" for p in churn_pred]
output["Churn_Probability"] = churn_proba.round(4)
output["Risk_Segment"] = pd.cut(
    churn_proba,
    bins=[-0.01, 0.4, 0.7, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"],
)

# 6. Save CSV for Power BI
output.to_csv("data/churn_predictions_for_powerbi.csv", index=False)
print("Saved: data/churn_predictions_for_powerbi.csv")
print(f"Total rows: {len(output)}")
