"""Feature engineering shared by training (churn_prediction.py) and the app.

Keeping this in one module means the saved model accepts the same raw inputs
the Streamlit form collects: the engineered features are rebuilt inside the
sklearn Pipeline, so training and prediction can never drift apart.
"""

import pandas as pd

ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with 15 engineered columns added."""
    d = df.copy()

    # --- service usage ---------------------------------------------------
    d["num_addon_services"] = (d[ADDON_SERVICES] == "Yes").sum(axis=1)
    d["streaming_count"] = (d[["StreamingTV", "StreamingMovies"]] == "Yes").sum(axis=1)
    d["has_internet"] = (d["InternetService"] != "No").astype(int)
    d["is_fiber"] = (d["InternetService"] == "Fiber optic").astype(int)
    d["has_protection"] = (
        (d["OnlineSecurity"] == "Yes") | (d["TechSupport"] == "Yes")
    ).astype(int)
    d["fiber_no_support"] = ((d["is_fiber"] == 1) & (d["has_protection"] == 0)).astype(int)

    # --- contract and payment behaviour ------------------------------------
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["is_electronic_check"] = (d["PaymentMethod"] == "Electronic check").astype(int)
    d["is_autopay"] = d["PaymentMethod"].str.contains("automatic").astype(int)

    # --- customer profile ---------------------------------------------------
    d["has_family"] = ((d["Partner"] == "Yes") | (d["Dependents"] == "Yes")).astype(int)
    d["is_new_customer"] = (d["tenure"] <= 6).astype(int)
    d["tenure_group"] = pd.cut(
        d["tenure"], bins=[-1, 12, 24, 48, 72], labels=["0-1y", "1-2y", "2-4y", "4-6y"]
    ).astype(str)

    # --- charges -------------------------------------------------------------
    d["avg_monthly_spend"] = d["TotalCharges"] / d["tenure"].clip(lower=1)
    d["charge_diff"] = d["MonthlyCharges"] - d["avg_monthly_spend"]
    d["charge_per_service"] = d["MonthlyCharges"] / (d["num_addon_services"] + 1)

    return d
