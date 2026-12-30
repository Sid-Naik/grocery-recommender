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

## App
```bash
uv run streamlit run streamlit_app.py
```
Pick a shopper, change their last order or the days since it, and see the 10 products most
likely to be in their next one. The app reads only the files in `artifacts/`, so it runs
without the dataset. The shoppers in `shoppers.json` are made up.

## Train
```bash
uv run python -m recommender.pipeline --sample-users 5000
uv run python -m recommender.pipeline
```
The first command is a quick check on 5,000 users and saves nothing. The second gives the
real numbers and saves the model, scores and app catalogue to `artifacts/`. It takes about
90 seconds and 2.7 GB of memory on two CPU cores.

## Results
Scored on 13,198 shoppers the model never saw:

| | Recall@10 | Precision@10 |
| --- | --- | --- |
| Most popular | 0.0688 | 0.0729 |
| Buy again | 0.3286 | 0.2747 |
| **LightGBM** | **0.3546** | **0.3000** |
| Ceiling | 0.5555 | 0.5161 |

The ceiling is a perfect ranking of products the shopper has already bought. It stays below 1
because baskets also contain products that are new to the shopper, and because 10 slots can't
cover a large basket.

## Model
One LightGBM classifier gives each product a shopper has bought before a chance of being in
their next order, and the top 10 are recommended. It uses nine features, such as how often
and how recently they bought the product. It never suggests a product they haven't bought.

## Baselines to beat
1. Most popular products overall
2. "Buy again": the user's own most frequently bought products

## Plan
1. Project setup and an empty app
2. Evaluation and the first baseline
3. Features and the "buy again" baseline
4. LightGBM model and results table
5. Streamlit app with made-up shoppers

## Dataset terms
"The Instacart Online Grocery Shopping Dataset 2017" is for non-commercial use only and can't
be passed on, so this repo holds no order data. It has only the trained model, overall scores,
and two totals for each of the 127 products in the app. See the
[dataset terms](https://gist.github.com/jeremystan/582eba13d6ee27ed465c43dc78934700).
