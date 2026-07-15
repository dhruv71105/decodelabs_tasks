# Project 3 — Unsupervised Learning: Customer Segmentation
### DecodeLabs Data Science Industrial Training Kit | Batch 2026

## 1. Overview

This project builds a complete customer segmentation pipeline using PCA-based dimensionality reduction and K-Means clustering, following the "Customer Segmentation Blueprint" methodology from the DecodeLabs training material: standardized scaling, PCA compression, K-Means clustering validated via the Elbow Method and Silhouette Score, and translation of raw clusters into named, actionable business personas.

## 2. Important Note on Dataset Source

The provided file `Dataset_for_Data_Analytics.xlsx` was inspected first, as required. It contains **1,200 e-commerce order transactions** (`OrderID`, `Date`, `CustomerID`, `Product`, `Quantity`, `UnitPrice`, `ShippingAddress`, `PaymentMethod`, `OrderStatus`, `TrackingNumber`, `ItemsInCart`, `CouponCode`, `ReferralSource`, `TotalPrice`).

**This dataset is not suitable for customer segmentation, for two concrete reasons:**

1. **Almost no repeat customers** — of 1,200 orders, 1,189 belong to distinct `CustomerID`s (only ~11 customers have more than one order). Behavioral segmentation requires repeat-purchase history that this dataset cannot provide.
2. **Too few behavioral/demographic columns** — the project brief explicitly requires reducing **20+ columns via PCA**; the uploaded file has only 14 columns total, several of which are non-behavioral identifiers/logistics fields (OrderID, TrackingNumber, ShippingAddress).

Per the task instructions, a **standard customer-segmentation dataset was used instead**. As this environment has no internet access to download the classic Kaggle "Mall Customer Segmentation" dataset referenced in the project brief (Age / Annual Income / Spending Score schema), a **synthetic dataset extending that schema to 26 realistic behavioral, transactional, and demographic features** was generated for **2,000 customers**, seeded from four latent customer archetypes to ensure genuine, discoverable cluster structure. This is disclosed here, in the notebook, and in the report.

## 3. Folder Structure

```
TASK 3/
│
├── Project3_Customer_Segmentation.ipynb   # Full analysis notebook
├── Project3_Report.docx                   # Professional internship report
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
│
├── Dataset/
│   ├── original_dataset_ecommerce_orders.xlsx      # Originally uploaded (unsuitable) file
│   ├── original_synthetic_customer_data.csv        # Raw synthetic dataset (pre-cleaning)
│   ├── cleaned_dataset.csv / .xlsx                 # Cleaned dataset
│   └── clustered_dataset.csv / .xlsx               # Final dataset with cluster labels + PCA coords
│
├── Figures/                          # All generated visualizations (.png)
│   ├── 01_missing_values.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_key_distributions.png
│   ├── 04_income_vs_spending.png
│   ├── 05_pca_explained_variance.png
│   ├── 06_elbow_method.png
│   ├── 07_silhouette_scores.png
│   ├── 08_pca_cluster_scatter.png
│   ├── 09_cluster_size_distribution.png
│   ├── 10_cluster_feature_comparison.png
│   ├── 11_cluster_boxplots.png
│   ├── 12_pairplot.png
│   ├── 13_silhouette_diagram.png
│   ├── 14_cluster_vs_archetype_check.png
│   └── 15_business_persona_summary.png
│
└── Results/
    ├── cluster_summary.csv                     # Persona statistics per cluster
    ├── summary_statistics.csv                  # Descriptive statistics
    ├── model_summary.csv                       # PCA/K-Means model configuration & metrics
    └── cluster_vs_reference_archetype.csv       # Sanity-check crosstab
```

## 4. Methodology

1. **Data Cleaning** — median imputation for missing values, duplicate row removal.
2. **EDA** — missing-value chart, correlation heatmap, key feature distributions.
3. **Feature Selection** — drop identifiers, label-encode categorical demographics (Gender, MaritalStatus, Region), retain 26 behavioral/transactional/demographic features.
4. **Feature Scaling** — `StandardScaler` applied to all 26 features (mean 0, variance 1).
5. **PCA** — full explained-variance curve computed (19 components needed for 95% cumulative variance); 2 components retained for clustering and visualization per the project brief.
6. **Optimal K** — determined via Elbow Method (WCSS) and Silhouette Score scan (K=2–10); K=4 selected, matching both diagnostics.
7. **K-Means Clustering** — final model trained with K=4 on the 2D PCA-reduced data.
8. **Visualization** — 2D PCA scatter with cluster centroids, cluster size bar chart, feature-comparison heatmap, boxplots, pairplot, and per-sample silhouette diagram.
9. **Persona Translation** — each cluster's statistical profile translated into a named, actionable business persona with tailored recommendations.

## 5. Key Results

| Metric | Value |
|---|---|
| Customers analyzed | 2,000 |
| Features used for clustering | 26 |
| Components for 95% variance | 19 |
| Components used for clustering/visualization | 2 (45.7% variance captured) |
| Optimal K (Elbow + Silhouette) | 4 |
| Final Silhouette Score | 0.659 |

### Cluster Summary

| Cluster | Persona | Size | Avg Age | Avg Income | Avg Spending Score | Avg Recency (days) |
|---|---|---|---|---|---|---|
| 0 | The Conservative Minimizers | 442 | 45.1 | $27,583 | 20.7 | 77.5 |
| 1 | The High-Value Trendsetters | 520 | 32.9 | $86,723 | 82.3 | 8.1 |
| 2 | The Budget-Conscious Explorers | 560 | 24.8 | $26,482 | 78.8 | 12.0 |
| 3 | The Affluent Conservatives | 478 | 41.5 | $88,358 | 17.7 | 60.7 |

Full statistics: `Results/cluster_summary.csv`.

## 6. Business Recommendations (Summary)

- **High-Value Trendsetters:** VIP loyalty tiers, early access, experiential marketing — protect this top-revenue segment.
- **Budget-Conscious Explorers:** Influencer campaigns, flash sales, buy-now-pay-later — convert high engagement into volume.
- **Affluent Conservatives:** High-touch relationship management and personalized curation — highest untapped revenue potential.
- **Conservative Minimizers:** Low-cost automated engagement and clear price-value messaging — minimize spend on this segment.

Full detail in `Project3_Report.docx`, Section on Business Recommendations.

## 7. How to Run

```bash
pip install -r requirements.txt
jupyter notebook Project3_Customer_Segmentation.ipynb
```

Run all cells top-to-bottom. All figures and result CSVs will regenerate into `Figures/` and `Results/`.

## 8. Skills Demonstrated

Dimensionality reduction (PCA) · K-Means clustering · distance metrics · StandardScaler normalization · Elbow Method & Silhouette Score validation · cluster visualization · business-intelligence translation · persona-driven marketing strategy.

---
**DecodeLabs** | www.decodelabs.tech | decodelabs.tech@gmail.com | Greater Lucknow, India
