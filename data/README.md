# Data

This project uses **real** data only — no synthetic data is generated anywhere.

## Source
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Kaggle, CC BY-NC-SA 4.0). ~100k real orders placed on Brazilian marketplaces
between 2016 and 2018, spanning customers, orders, items, payments, reviews
(with free-text Portuguese comments), products, sellers and geolocation.

## How to get it
The data is **not** committed (see `.gitignore`). Reproduce locally:

```bash
# 1. Put your Kaggle token at ~/.kaggle/kaggle.json  (kaggle.com/settings -> API)
# 2. Download + unzip into data/raw/
python -m src.data.download
# 3. Build the processed feature tables into data/processed/
python -m src.data.build_features
```

## Layout
| Folder | Contents | Committed? |
|--------|----------|-----------|
| `data/raw/` | 9 original Olist CSVs | no |
| `data/processed/` | `order_master`, `customer_features`, `order_model`, `reviews_clean`, `daily_sales`, `product_catalog`, `customer_segments` (parquet) | no |
| `data/external/` | any extra reference data | no |
