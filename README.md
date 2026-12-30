# Grocery recommender

Recommends the next products a shopper is likely to buy, using past orders
from the Instacart dataset. Built end to end: data, baselines, model,
offline evaluation and a small Streamlit app.

**Status:** in progress (started Dec 2026)

## Problem
Given a user's past orders, predict which products will be in their next order.

## Data
Instacart Market Basket Analysis (Kaggle): about 3 million orders from about
200,000 users across about 50,000 products. Not stored in this repo. To fetch it:

```bash
uv sync
uv run python -m scripts.download
```

## Evaluation
- Split: by user. 80% fit the model, 10% decide when to stop training, 10% are the test set.
- Features come only from past orders. Each user's final order is only the answer.
- Metric: Recall@10 (share of the next order's products found in the top 10),
  plus Precision@10.

## Run
```bash
uv run python -m recommender.pipeline --sample-users 5000
uv run python -m recommender.pipeline
```
The first command is a quick check on 5,000 users. The second gives the real numbers.

## Baselines to beat
1. Most popular products overall
2. "Buy again": the user's own most frequently bought products

## Plan
1. Project setup and an empty app
2. Evaluation and the first baseline
3. Features and the "buy again" baseline
4. LightGBM model and results table
5. Streamlit app with made-up shoppers
