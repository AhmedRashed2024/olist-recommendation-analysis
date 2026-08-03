# Olist Recommendation Analysis

Multi-angle analysis of a product recommender built on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): coverage metrics, TF-IDF personalization, delivery-bias deconfounding, and review-text validation — all in pandas, runnable in Jupyter/Colab.

## Contents

- **`olist_analysis.ipynb`** — the full notebook
- **`data/`** — the 9 raw Olist CSVs (customers, orders, order items, reviews, products, sellers, payments, geolocation, category translation)

## What's inside the notebook

- **EDA** — payment mix, order status, top products/categories, monthly trend, repeat-buyer value, delivery-days vs review-score correlation
- **Part B — Favourite-category recommender**: per-customer top-5 picks ranked by review quality
- **Coverage report**: category/product/review coverage and recommendation-to-review alignment
- **Balanced TF-IDF**: per-user personalized re-ranking, tuned to widen product coverage without overfitting (quality shortlist + price-band constraint), with concentration (Gini) and trust diagnostics
- **Angle 1 — Deconfounded quality**: isolates the effect of late deliveries on review scores and re-ranks products on-time-only, with before/after coverage of the recommendation-worthy pool
- **Angle 2 — TF-IDF on review text**: validates Angle 1 by showing customers' own complaint language separates delivery complaints from product complaints (before/after TF-IDF word lists)

## Running it

Open `olist_analysis.ipynb` in Jupyter or upload to Google Colab; the notebook expects the CSVs in a `data/` folder alongside it (or edit `DATA_DIR` in the first cell).

Dependencies: `pandas` only — no scikit-learn or external ML libraries.
