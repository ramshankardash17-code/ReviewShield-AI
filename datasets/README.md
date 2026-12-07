# Datasets Documentation

## 1. Training Benchmark Dataset (Kaggle via `kagglehub`)
- **Dataset:** `mexwell/fake-reviews-dataset` (`fake reviews dataset.csv`)
- **Source:** Kaggle (`https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset`)
- **Loader:** `kagglehub.load_dataset(KaggleDatasetAdapter.PANDAS, "mexwell/fake-reviews-dataset", "fake reviews dataset.csv")`
- **Size:** 40,432 reviews across 10 e-commerce categories (`Kindle_Store_5`, `Books_5`, `Pet_Supplies_5`, `Home_and_Kitchen_5`, `Electronics_5`, `Sports_and_Outdoors_5`, `Tools_and_Home_Improvement_5`, `Clothing_Shoes_and_Jewelry_5`, `Toys_and_Games_5`, `Movies_and_TV_5`).
- **Columns:**
  - `category`: Product category string
  - `rating`: Numeric star rating (`1.0` to `5.0`)
  - `label`: Ground-truth class (`CG` = Computer-Generated / suspicious fake review, `OR` = Original / real customer review; balanced 20,216 CG / 20,216 OR)
  - `text_`: Raw review text
- **Limitations:**
  - Does not contain `reviewer_id`, `review_date`, or `verified_purchase` metadata; therefore, supervised models trained on this corpus rely on text and rating features only, while behavioural features are computed dynamically at inference/investigation time when reviewer history is available in uploaded or live datasets.
  - Computer-generated reviews in benchmark corpora may differ from human-written paid opinion spam in live marketplaces; model probabilities must always be interpreted as risk signals for human review, not proof of fraud.

To download locally via `kagglehub`:
```bash
python scripts/download_dataset.py
```

## 2. Built-in Demonstration Dataset (`datasets/sample_reviews.csv`)
- **Purpose:** Provides immediate out-of-the-box demonstration data (`is_sample = true`, `dataset_source = "sample_demo"`) across multiple products, reviewers, dates, sentiments, and exact/near-duplicate patterns.
- **Important:** Demonstration records are curated examples for UI & workflow testing and are explicitly flagged as `sample_demo` in PostgreSQL and the UI. Never treat demonstration records as real-world marketplace observations.
