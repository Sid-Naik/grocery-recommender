# Grocery recommender

Recommends the next products a shopper is likely to buy, using past orders
from the Instacart dataset. Built end to end: data, baselines, model,
offline evaluation and a small serving API.

**Status:** in progress (started Dec 2026)

## Problem
Given a user's past orders, predict which products will be in their next order.

## Data
Instacart Market Basket Analysis (Kaggle): about 3 million orders from about
200,000 users across about 50,000 products. Not stored in this repo;
```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("yasserh/instacart-online-grocery-basket-analysis-dataset")

print("Path to dataset files:", path)
```

## Evaluation
- Split: each user's last order is the test set; earlier orders are for training.
- Metric: Recall@10 (share of the next order's products found in the top 10),
  plus Precision@10.

## Baselines to beat
1. Most popular products overall
2. "Buy again": the user's own most frequently bought products

## Plan
1. Data loading and exploration
2. Baselines and the evaluation harness
3. Model: implicit ALS candidates, re-ranked with LightGBM
4. Results table against the baselines, then a FastAPI demo endpoint
