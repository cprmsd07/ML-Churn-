# Customer Churn Prediction

## Problem
A telecom company loses customers each month and wants to identify those
at risk of leaving, so it can act before they go. This is a binary
classification task on the Telco Customer Churn dataset
(7,043 customers, 21 columns). About 27% of customers churn, so the
classes are imbalanced.

## Key findings from EDA
- Churners are newer customers (median tenure about 10 months vs about 38).
- Churners pay more per month (median about 80 vs about 64), but the
  groups overlap heavily.
- tenure and TotalCharges are strongly correlated, so they overlap.
-  Churn rate by contract type: 43% (month-to-month), 11% (one year),
  3% (two year).

## Approach
1. Cleaned the data: fixed TotalCharges (text to number), dropped
   customerID, encoded Yes/No columns and one-hot encoded categories.
2. Stratified 80/20 train/test split, scaled the number columns using
   training data only.
3. Baseline: logistic regression, evaluated with recall, precision, F1
   and ROC-AUC, not accuracy alone.

## Baseline results (test set)
| Model | Accuracy | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Always "No" | 0.73 | 0.00 | n/a | 0.00 | 0.50 |
| Logistic regression (threshold 0.5) | 0.81 | 0.56 | 0.66 | 0.60 | 0.84 |

Lowering the threshold to 0.3 raises recall to 0.76 and lowers
precision to 0.52.

## What the baseline model learned
Lower churn risk: two-year contract, longer tenure, no internet service,
online security, tech support. Higher churn risk: fiber optic internet,
electronic check payment, paperless billing.

## Next steps
Cross-validation, tree-based models, imbalance handling, tuning,
SHAP explanations, API and Docker.