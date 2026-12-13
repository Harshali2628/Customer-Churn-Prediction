"""Train, tune and evaluate the churn model, then save it with its metrics.

Run:  python churn_prediction.py
Outputs: models/churn_model.pkl, models/metrics.json, screenshots/*.png
"""

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from features import add_features

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_model.pkl"
METRICS_PATH = "models/metrics.json"
RANDOM_STATE = 42
N_SEARCH_ITER = 20


def load_data():
    raw = pd.read_csv(DATA_PATH)
    df = raw.drop("customerID", axis=1)

    # 11 customers have a blank TotalCharges (they are brand-new, tenure = 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_total_charges = int(df["TotalCharges"].isna().sum())
    df = df.dropna().reset_index(drop=True)

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    info = {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "blank_total_charges_dropped": blank_total_charges,
        "churn_rate": round(float(df["Churn"].mean()), 4),
    }
    return df.drop("Churn", axis=1), df["Churn"], info


def build_pipeline(engineer=True, **rf_params):
    """Feature engineering -> one-hot encoding -> Random Forest, in ONE pipeline.

    Everything is fitted on training data only, which prevents data leakage.
    """
    feature_step = FunctionTransformer(
        add_features if engineer else None, validate=False
    ).set_output(transform="pandas")

    preprocess = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                make_column_selector(dtype_exclude="number"),
            )
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("features", feature_step),
            ("pre", preprocess),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, **rf_params)),
        ]
    )


def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def show(name, m):
    print(
        f"{name:28s} accuracy {m['accuracy']*100:5.1f}%  precision {m['precision']:.2f}  "
        f"recall {m['recall']:.2f}  F1 {m['f1']:.2f}  ROC-AUC {m['roc_auc']:.3f}"
    )


def save_plots(baseline, tuned, X_test, y_test, threshold):
    os.makedirs("screenshots", exist_ok=True)

    # ROC curve: baseline vs tuned
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(baseline, X_test, y_test, name="Baseline RF", ax=ax)
    RocCurveDisplay.from_estimator(tuned, X_test, y_test, name="Tuned RF", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC Curve (held-out test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("screenshots/roc_curve.png", dpi=150)
    plt.close(fig)

    # Confusion matrix of the tuned model at the chosen threshold
    proba = tuned.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int),
        display_labels=["Stay", "Churn"], cmap="Blues", ax=ax,
    )
    ax.set_title(f"Confusion Matrix (threshold {threshold:.2f})")
    fig.tight_layout()
    fig.savefig("screenshots/confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Top-15 feature importances
    names = tuned.named_steps["pre"].get_feature_names_out()
    importances = tuned.named_steps["clf"].feature_importances_
    top = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([names[i].split("__")[-1] for i in top], importances[top], color="#4C78A8")
    ax.set_title("Top 15 Feature Importances (tuned Random Forest)")
    fig.tight_layout()
    fig.savefig("screenshots/feature_importance.png", dpi=150)
    plt.close(fig)


def main():
    X, y, info = load_data()
    print(
        f"Rows: {info['raw_rows']} raw -> {info['clean_rows']} clean "
        f"({info['blank_total_charges_dropped']} blank TotalCharges dropped)"
    )
    print(
        f"Churn rate: {info['churn_rate']*100:.1f}%  |  "
        f"majority-class baseline accuracy: {(1-info['churn_rate'])*100:.1f}%\n"
    )

    # Stratified split keeps the churn ratio equal in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 1) Baseline = the original approach: raw features, default Random Forest.
    baseline = build_pipeline(engineer=False).fit(X_train, y_train)
    baseline_metrics = evaluate(y_test, baseline.predict_proba(X_test)[:, 1])
    show("Baseline (raw, default RF)", baseline_metrics)

    # 2) Tuned model: engineered features + RandomizedSearchCV (5-fold, ROC-AUC).
    n_engineered = add_features(X).shape[1] - X.shape[1]
    print(f"\nEngineered features: {n_engineered}. Tuning (this takes a few minutes)...")
    search_space = {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [6, 8, 10, 12, None],
        "clf__min_samples_leaf": [1, 3, 5, 8, 12],
        "clf__min_samples_split": [2, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.3],
        "clf__class_weight": [None, "balanced", "balanced_subsample"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    start = time.perf_counter()
    search = RandomizedSearchCV(
        build_pipeline(engineer=True, n_jobs=-1),
        search_space,
        n_iter=N_SEARCH_ITER,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    ).fit(X_train, y_train)
    tuned = search.best_estimator_
    print(f"Best params: { {k.replace('clf__', ''): v for k, v in search.best_params_.items()} }")
    print(f"CV ROC-AUC: {search.best_score_:.3f}  ({time.perf_counter()-start:.0f}s)")

    # 3) Pick the decision threshold using out-of-fold predictions on the TRAIN
    #    set only, so the test set stays untouched.
    oof = cross_val_predict(tuned, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.20, 0.66, 0.01)
    threshold = float(grid[int(np.argmax([f1_score(y_train, oof >= t) for t in grid]))])

    # 4) Final, honest evaluation on the held-out test set.
    tuned_metrics = evaluate(y_test, tuned.predict_proba(X_test)[:, 1], threshold)
    print(f"\nDecision threshold (best OOF F1): {threshold:.2f}\n")
    show("Baseline (raw, default RF)", baseline_metrics)
    show("Tuned RF (engineered)", tuned_metrics)

    # 5) Save model, metrics and plots.
    os.makedirs("models", exist_ok=True)
    joblib.dump(tuned, MODEL_PATH)
    metrics = {
        "dataset": info,
        "split": {"train": len(y_train), "test": len(y_test), "stratified": True},
        "engineered_features": n_engineered,
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "cv_roc_auc": round(float(search.best_score_), 4),
        "threshold": round(threshold, 2),
        "baseline": baseline_metrics,
        "tuned": tuned_metrics,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    save_plots(baseline, tuned, X_test, y_test, threshold)
    print(f"\nSaved {MODEL_PATH}, {METRICS_PATH} and plots in screenshots/")


if __name__ == "__main__":
    main()
