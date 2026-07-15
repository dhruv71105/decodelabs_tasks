# Project 2 — Supervised Learning: Fraud Detection Pipeline
### DecodeLabs Data Science Industrial Training Kit | Batch 2026

## 1. Overview

This project builds and evaluates a fraud-detection classification pipeline on a highly imbalanced transaction dataset. It follows the "Leak-Free Pipeline" methodology from the DecodeLabs training material: correct train/test splitting, train-only scaling, train-only SMOTE oversampling, hyperparameter-tuned Logistic Regression and Random Forest models, and evaluation using Precision, Recall, F1, and ROC-AUC instead of misleading Accuracy.

## 2. Important Note on Dataset Source

The provided file `Dataset_for_Data_Analytics.xlsx` was inspected first, as required. It contains **1,200 rows of e-commerce order data** (columns: `OrderID`, `Date`, `CustomerID`, `Product`, `Quantity`, `UnitPrice`, `ShippingAddress`, `PaymentMethod`, `OrderStatus`, `TrackingNumber`, `ItemsInCart`, `CouponCode`, `ReferralSource`, `TotalPrice`).

**This dataset has no fraud/target label column and is not suitable for a fraud-detection classification task.**

Per the task instructions, a **standard fraud-detection dataset was used instead**. Since this environment has no internet access to download the actual Kaggle "Credit Card Fraud Detection" dataset referenced in the project brief (284,807 transactions, 0.17% fraud rate, `Time`/`V1`–`V28`/`Amount`/`Class` schema), a **synthetic dataset that reproduces that exact schema and statistical profile** was generated programmatically (`Dataset/original_synthetic_creditcard.csv`, 50,040 rows, ~0.17% fraud rate, with injected missing values and duplicate rows to allow genuine data-cleaning demonstration). This is clearly disclosed here, in the notebook, and in the report.

## 3. Folder Structure

```
TASK 2/
│
├── Project2_Fraud_Detection.ipynb   # Full analysis notebook
├── Project2_Report.docx             # Professional written report
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
│
├── Dataset/
│   ├── original_synthetic_creditcard.csv   # Raw dataset (pre-cleaning)
│   ├── cleaned_dataset.csv                 # Cleaned dataset (CSV)
│   └── cleaned_dataset.xlsx                # Cleaned dataset (Excel)
│
├── Figures/                          # All generated visualizations (.png)
│   ├── 01_class_imbalance.png
│   ├── 02_class_imbalance_pie.png
│   ├── 03_amount_distribution.png
│   ├── 04_time_distribution.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_smote_before_after.png
│   ├── 07_confusion_matrix_logistic_regression.png
│   ├── 07_confusion_matrix_random_forest.png
│   ├── 08_roc_curve_comparison.png
│   ├── 09_feature_importance.png
│   ├── 10_logreg_coefficients.png
│   └── 11_model_comparison.png
│
└── Results/
    ├── model_metrics.csv                          # Final metric comparison
    ├── feature_importance.csv                     # Random Forest feature importances
    ├── summary_statistics.csv                     # Descriptive statistics
    ├── classification_report_logistic_regression.txt
    └── classification_report_random_forest.txt
```

## 4. Methodology

1. **Data Cleaning** — median imputation for missing values, duplicate row removal.
2. **EDA** — class-imbalance visualization, Amount/Time distributions, correlation heatmap.
3. **Train/Test Split** — stratified 80/20 split performed *before* any scaling or resampling.
4. **Scaling** — `StandardScaler` fit on the training set only, applied to test set.
5. **SMOTE** — applied only to the training set. Because `imbalanced-learn` was unavailable in this offline execution environment, a compact from-scratch SMOTE implementation (k-NN based interpolation, identical to the standard SMOTE formula) is included directly in the notebook. It is a drop-in replacement — see `requirements.txt` for how to swap in `imbalanced-learn` in a networked environment.
6. **Model Training & Tuning** — Logistic Regression and Random Forest, each tuned via `GridSearchCV` (ROC-AUC scoring, stratified k-fold CV).
7. **Evaluation** — Precision, Recall, F1, ROC-AUC, confusion matrices, ROC curves — all computed on the untouched, naturally imbalanced test set.
8. **Feature Importance** — Random Forest importances and Logistic Regression coefficients.

## 5. Key Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9998 | 0.895 | 1.000 | 0.944 | 1.000 |
| Random Forest | 0.9995 | 0.929 | 0.765 | 0.839 | 0.999 |

Top predictive features (Random Forest): `V14`, `V18`, `V4`, `V10`, `V11`.

**Interpretation:** Logistic Regression achieved perfect Recall on the test set (caught every fraudulent transaction) with strong Precision, giving it the highest ROC-AUC. Random Forest was more conservative (higher Precision, lower Recall), missing more fraud cases but generating fewer false alarms. The right model depends on the business's relative cost of false negatives (missed fraud) vs. false positives (blocked legitimate customers) — see the full trade-off discussion in `Project2_Report.docx`.

## 6. How to Run

```bash
pip install -r requirements.txt
jupyter notebook Project2_Fraud_Detection.ipynb
```

Run all cells top-to-bottom. All figures and result CSVs will regenerate into `Figures/` and `Results/`.

## 7. Skills Demonstrated

Classification algorithms · imbalanced-data handling (SMOTE) · Scikit-Learn model pipelines · hyperparameter tuning (GridSearchCV) · leak-free train/test methodology · Precision/Recall/ROC-AUC evaluation · feature importance analysis · business-oriented insight generation.

---
**DecodeLabs** | www.decodelabs.tech | decodelabs.tech@gmail.com | Greater Lucknow, India
