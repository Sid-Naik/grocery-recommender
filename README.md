# Grocery recommender

Predicts the 10 products a shopper is most likely to put in their next order, using their past
orders. Built end to end on the Instacart dataset: data, baselines, model, offline evaluation
and a live app.

**[Try the live app](https://sid-naik-grocery-recommender.streamlit.app/)**. If it's asleep,
click the button to wake it.

![The app showing a made-up shopper's last order and 10 suggestions, each with a chance and a reason](images/app.png)

## Results
Scored on 13,198 shoppers the model never saw:

| | Recall@10 | Precision@10 |
| --- | --- | --- |
| Most popular | 0.0688 | 0.0729 |
| Buy again | 0.3286 | 0.2747 |
| **LightGBM** | **0.3546** | **0.3000** |
| Ceiling | 0.5555 | 0.5161 |

- **Recall@10** is the share of the next order found in the 10 suggestions. **Precision@10** is
  the share of the 10 suggestions that were bought.
- **Most popular** suggests the same 10 best sellers to everyone.
- **Buy again** suggests the products each shopper has bought most often.
- **Ceiling** is a perfect ranking of products the shopper has already bought. It stays below 1
  because baskets also contain products that are new to the shopper, and because 10 slots can't
  cover a large basket.

## How it works
One LightGBM classifier gives each product a shopper has bought before a chance of being in
their next order, and the top 10 are recommended. It uses nine features, such as how often and
how recently they bought the product.

- **No leaks:** features come only from past orders. Each shopper's final order is only the answer.
- **Split by shopper:** 80% fit the model, 10% decide when to stop training and 10% are the test set.
- **Same features everywhere:** training and the app call the same `build_features` function.

## What it can't do
- It never suggests a product the shopper hasn't bought.
- It has nothing to suggest to a new shopper with no past orders.
- The app covers 127 products, and its shoppers are made up.

## Run the app
```bash
uv sync
uv run streamlit run streamlit_app.py
```
The app reads only saved files in this repo, so it runs without the dataset.

## Train the model
The first command downloads the Instacart data from
[Kaggle](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset):
about 3 million orders from about 200,000 shoppers. The other two train the model.
```bash
uv run python -m scripts.download
uv run python -m recommender.pipeline --sample-users 5000
uv run python -m recommender.pipeline
```
The 5,000-shopper run is a quick check and saves nothing. The full run saves the model, scores
and app catalogue to `artifacts/`. It takes about 90 seconds and 2.7 GB of memory on two CPU
cores.

## Dataset terms
"The Instacart Online Grocery Shopping Dataset 2017" is for non-commercial use only and can't
be passed on, so this repo holds no order data. It has only the trained model, overall scores,
and two totals for each of the 127 products in the app. See the
[dataset terms](https://gist.github.com/jeremystan/582eba13d6ee27ed465c43dc78934700).
