# Customer Churn Prediction System

Predicts whether a telecom customer is likely to churn (leave) or stay, so a
business can act before the customer is lost. Built on the Telco Customer Churn
dataset (7,043 customers) and deployed as an interactive Streamlit app. Model
predictions can also be exported for Power BI dashboards.

🚀 **Live Demo:** [customer-churn-prediction app](https://customer-churn-prediction-yhoc8f2nt6aueuz9phpm64.streamlit.app)

## Results (held-out, stratified test set of 1,407 customers)

Only about **26.6%** of customers churn, so a model that always says "stay"
already scores 73.4% accuracy. That is why accuracy alone is not used to judge
this model; recall (how many real churners we catch) matters most.

| Metric    | Baseline (raw features, default RF) | Tuned RF (engineered features) |
|-----------|-------------------------------------|--------------------------------|
| Recall    | 0.51                                | **0.74**                       |
| ROC-AUC   | 0.813                               | **0.837**                      |
| F1-score  | 0.57                                | **0.63**                       |
| Precision | 0.63                                | 0.55                           |
| Accuracy  | 79.1%                               | 76.9%                          |

The tuned model gives up a little accuracy and precision to catch many more
churners (278 of 374 instead of 192). In a retention setting, missing a real
churner costs more than sending an offer to someone who would have stayed.
5-fold cross-validated ROC-AUC on the training set: 0.850.

Exact numbers for your own run are saved in `models/metrics.json`.

## Key Insight

Contract type is the strongest signal: **month-to-month customers churn at
42.7%, compared to only 2.8% on two-year contracts**. The biggest retention
opportunity is moving month-to-month customers onto longer plans.

## What the pipeline does

1. **Data cleaning:** drops `customerID`, converts `TotalCharges` to numeric
   (11 blank values, all customers with tenure 0, are removed).
2. **EDA (`eda.py`):** class balance, churn rate by category, numeric
   distributions and correlations. Key findings: month-to-month contracts churn
   at 42.7% (vs 2.8% on two-year contracts), fiber optic customers at 41.9%,
   electronic-check payers at 45.3%, and churners have a much lower median
   tenure (10 vs 38 months).
3. **Feature engineering (`features.py`):** 15 engineered features such as
   number of add-on services, month-to-month flag, autopay flag, tenure group,
   average monthly spend and charge difference.
4. **Modelling (`churn_prediction.py`):** one scikit-learn `Pipeline`
   (feature engineering, one-hot encoding, Random Forest), so all preprocessing
   is fitted on training data only (no data leakage).
5. **Tuning:** `RandomizedSearchCV` with 5-fold stratified cross-validation,
   optimising ROC-AUC.
6. **Threshold selection:** the decision threshold is chosen from out-of-fold
   predictions on the training set, so the test set stays untouched.
7. **Deployment (`app.py`):** Streamlit app that returns the churn probability
   and a prediction for a customer in under 2 seconds.
8. **Power BI export (`export_predictions.py`):** scores every customer with
   the saved model and writes `data/churn_predictions_for_powerbi.csv`, which
   can be loaded into Power BI to build churn dashboards.

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib,
Power BI

## How to run

```bash
git clone https://github.com/Harshali2628/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt

python eda.py                  # EDA findings and plots
python churn_prediction.py     # train, tune, evaluate, save model + metrics
python export_predictions.py   # export predictions CSV for Power BI
streamlit run app.py           # launch the app
```

## Project structure

```
Customer-Churn-Prediction/
├── app.py                  # Streamlit app
├── churn_prediction.py     # training, tuning, evaluation
├── features.py             # shared feature engineering
├── eda.py                  # exploratory data analysis
├── export_predictions.py   # predictions export for Power BI
├── requirements.txt
├── data/                   # Telco churn CSV, churn_predictions_for_powerbi.csv
├── models/                 # churn_model.pkl, metrics.json
└── screenshots/            # EDA plots, ROC curve, app screenshots
```

## Plots

| ROC curve | Confusion matrix | Feature importance |
|-----------|------------------|--------------------|
| ![ROC](screenshots/roc_curve.png) | ![CM](screenshots/confusion_matrix.png) | ![FI](screenshots/feature_importance.png) |

## Limitations and future improvements
- Single dataset, no time dimension, so the model cannot be checked for drift.
- Random Forest feature importance can favour correlated features; SHAP would
  give per-prediction explanations.
- Try gradient boosting (XGBoost / LightGBM) and cost-based threshold selection.
- Cloud deployment and model monitoring.

## Author
**Harshali Panchal**
B.Tech CSE (AI & ML), VIT Bhopal
- 💻 GitHub: [Harshali2628](https://github.com/Harshali2628)
- 💼 LinkedIn: [harshali-panchal](https://www.linkedin.com/in/harshali-panchal-771b6324a)