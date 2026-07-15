# Project 4 — NLP & Sentiment Analysis
### DecodeLabs Data Science Industrial Training Kit | Batch 2026 (Optional Mastery Phase)

## 1. Overview

This project builds a complete NLP sentiment-analysis pipeline that reads unstructured product review text and classifies it as **Positive** or **Negative**, following the "Project 4 Architecture" (Ingest → Pre-Process → Vectorize → Model) from the DecodeLabs training material: a strict text-cleaning pipeline with negation-safe stop-word removal and lemmatization, TF-IDF vectorization with unigrams and bigrams stored in sparse CSR format, and Multinomial Naive Bayes / Linear SVM classifiers evaluated with a full metrics suite.

## 2. Important Note on Dataset Source

The provided file `Dataset_for_Data_Analytics.xlsx` was inspected first, as required. It contains **1,200 e-commerce order transactions** (`OrderID`, `Date`, `CustomerID`, `Product`, `Quantity`, `UnitPrice`, `ShippingAddress`, `PaymentMethod`, `OrderStatus`, `TrackingNumber`, `ItemsInCart`, `CouponCode`, `ReferralSource`, `TotalPrice`).

**This dataset contains no free-text review column and no sentiment label of any kind** — it is purely structured transactional/logistics data, with nothing resembling natural-language text for NLP to process.

Per the task instructions, a **standard sentiment-analysis dataset was used instead**. As this environment has no internet access to download a public dataset such as IMDb Movie Reviews or Amazon Product Reviews, a **synthetic product-review dataset was generated programmatically**: 3,030 reviews (~1,500 Positive, ~1,500 Negative) across 20 product categories, built from varied sentence templates and deliberately injected with realistic noise (HTML tags, URLs, star ratings, mixed casing, punctuation, negations, and ambiguous/overlapping-vocabulary reviews). This is clearly disclosed here, in the notebook, and in the report.

**Note on classifier performance:** the synthetic reviews are generated from template sentence banks with fairly distinctive positive/negative vocabulary, so the resulting classification task is easier than real-world review data (which contains far more sarcasm, mixed sentiment, and ambiguous phrasing). Reported metrics demonstrate a correctly engineered pipeline rather than benchmark real-world sentiment-classification difficulty.

## 3. A Note on NLTK/WordNet/WordCloud

This offline environment has no internet access, so `nltk` (stopwords/wordnet corpora) and `wordcloud` could not be installed. The notebook implements drop-in equivalents:
- A curated English stop-word list with **negation words explicitly excluded** (`not`, `no`, `never`, `n't`, etc.) — solving the exact "Stop-Word Trap" described in the project brief.
- A **rule-based lemmatizer** (irregular-word lookup + morphological suffix rules), conceptually equivalent to `WordNetLemmatizer`.
- A **matplotlib-based word-cloud renderer** in place of the `wordcloud` package.

These are documented in `requirements.txt` with guidance on swapping in the real NLTK/WordCloud toolchain if internet access is available.

## 4. Folder Structure

```
TASK 4/
│
├── Project4_NLP_Sentiment_Analysis.ipynb   # Full analysis notebook
├── Project4_Report.docx                    # Professional internship report
├── README.md                               # This file
├── requirements.txt                        # Python dependencies
│
├── Dataset/
│   ├── original_dataset_ecommerce_orders.xlsx   # Originally uploaded (unsuitable) file
│   ├── original_synthetic_reviews.csv           # Raw synthetic reviews (pre-cleaning)
│   ├── cleaned_dataset.csv / .xlsx              # Cleaned dataset
│   └── processed_dataset.csv / .xlsx            # Dataset with cleaned/tokenized text column
│
├── Figures/                          # All generated visualizations (.png)
│   ├── 01_missing_values.png
│   ├── 02_class_distribution.png
│   ├── 03_review_length_distribution.png
│   ├── 04_wordcloud_positive.png
│   ├── 05_wordcloud_negative.png
│   ├── 06_top_words_pos_neg.png
│   ├── 07_tfidf_feature_distribution.png
│   ├── 08_confusion_matrix_multinomial_naive_bayes.png
│   ├── 08_confusion_matrix_linear_svm.png
│   ├── 09_roc_curve.png
│   ├── 10_precision_recall_curve.png
│   ├── 11_feature_importance.png
│   └── 12_model_comparison_chart.png
│
└── Results/
    ├── model_metrics.csv                       # Final metric comparison
    ├── model_comparison.csv                     # Same comparison table (explicit deliverable)
    ├── classification_report.csv                # Per-class precision/recall/F1
    ├── summary_statistics.csv                   # Descriptive statistics
    ├── tfidf_features.csv                       # TF-IDF matrix snapshot (200 docs x 300 features)
    ├── top_positive_words.csv / top_negative_words.csv
    └── top_predictive_words_positive.csv / top_predictive_words_negative.csv
```

## 5. Methodology

1. **Data Cleaning** — drop rows missing review text/label, median/mode imputation for auxiliary fields, duplicate removal.
2. **EDA** — class distribution, review length analysis (character/word counts) by sentiment.
3. **Text Pre-Processing** — lowercasing → HTML tag removal → URL removal → number removal → negation-safe contraction expansion → punctuation removal → tokenization → negation-preserving stop-word removal → rule-based lemmatization.
4. **Word Frequency Analysis** — top words and word clouds per sentiment class.
5. **TF-IDF Vectorization** — unigrams + bigrams, `max_features=5000`, `min_df=2`, `max_df=0.9`, stored as SciPy CSR sparse matrices.
6. **Model Building** — Multinomial Naive Bayes (baseline) and Linear SVM (comparison model, calibrated for probability outputs).
7. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold stratified cross-validation, confusion matrices, ROC and Precision-Recall curves.
8. **Feature Importance** — log-odds ratio of TF-IDF terms between classes, identifying top predictive words for each sentiment.
9. **Custom Prediction** — a `predict_sentiment()` function that classifies any user-supplied review text live in the notebook.

## 6. Key Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | CV Accuracy (5-fold) |
|---|---|---|---|---|---|---|
| Multinomial Naive Bayes | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 ± 0.000 |
| Linear SVM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 ± 0.000 |

Top predictive words include distinctly positive terms (`highly recommend`, `no complaints`) and distinctly negative terms (`not recommend`, `waste`, `not worth`, `never buy`) — confirming the negation-preserving pipeline correctly captures negated sentiment phrases rather than discarding them.

Full detail in `Results/model_metrics.csv` and `Project4_Report.docx`.

## 7. How to Run

```bash
pip install -r requirements.txt
jupyter notebook Project4_NLP_Sentiment_Analysis.ipynb
```

Run all cells top-to-bottom. All figures and result CSVs will regenerate into `Figures/` and `Results/`. The final section lets you type any custom review text and get a live Positive/Negative prediction.

## 8. Skills Demonstrated

Natural Language Processing (custom NLTK-equivalent pipeline) · text vectorization (TF-IDF, n-grams, sparse CSR matrices) · negation-aware stop-word handling · rule-based lemmatization · Multinomial Naive Bayes & Linear SVM classification · cross-validation · ROC/PR curve analysis · feature importance interpretation · unstructured data handling.

---
**DecodeLabs** | www.decodelabs.tech | decodelabs.tech@gmail.com | Greater Lucknow, India
