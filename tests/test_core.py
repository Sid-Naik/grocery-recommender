import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from recommender.baselines import buy_again, ceiling, popular, top_k
from recommender.data import (
    LINE_TYPES,
    ORDER_TYPES,
    build_gaps,
    build_history,
    build_truth,
    load_lines,
    load_orders,
    pick_users,
    split_of,
)
from recommender.evaluate import score_at_k
from recommender.features import FEATURES, build_features, product_stats
from recommender.model import add_labels, add_scores, train

ORDERS_CSV = """\
order_id,user_id,eval_set,order_number,order_dow,order_hour_of_day,days_since_prior_order
1,1,prior,1,2,8,
2,1,prior,2,3,7,15.0
3,1,train,3,3,12,21.0
4,2,prior,1,4,7,
5,2,test,2,4,15,29.0
"""
PRIOR_CSV = """\
order_id,product_id,add_to_cart_order,reordered
1,10,1,0
2,10,1,1
2,11,2,0
4,12,1,0
"""
TRAIN_CSV = """\
order_id,product_id,add_to_cart_order,reordered
3,10,1,1
3,13,2,0
"""


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "orders.csv").write_text(ORDERS_CSV)
    (tmp_path / "order_products__prior.csv").write_text(PRIOR_CSV)
    (tmp_path / "order_products__train.csv").write_text(TRAIN_CSV)
    return tmp_path


def test_every_user_gets_one_repeatable_split():
    users = pl.DataFrame({"user_id": range(1, 101)})
    first = users.with_columns(split=split_of())
    second = users.reverse().with_columns(split=split_of()).sort("user_id")

    assert first.equals(second)
    assert dict(first["split"].value_counts().iter_rows()) == {"fit": 80, "valid": 10, "test": 10}


def test_users_without_a_known_final_order_are_dropped(data_dir):
    assert load_orders(data_dir)["user_id"].unique().to_list() == [1]


def test_history_and_truth_never_share_an_order(data_dir):
    orders = load_orders(data_dir)
    prior, train = load_lines(data_dir, "prior"), load_lines(data_dir, "train")
    everything = pl.concat([prior, train])

    assert sorted(build_history(orders, everything).rows()) == [(1, 10, 1), (1, 10, 2), (1, 11, 2)]
    assert sorted(build_truth(orders, everything).rows()) == [(1, 10), (1, 13)]


def test_picking_users_repeats_and_keeps_whole_users():
    orders = pl.DataFrame({"user_id": [1, 1, 2, 2, 3, 3], "order_id": range(6)})
    picked = pick_users(orders, 2, seed=7)

    assert picked.height == 4
    assert picked["user_id"].n_unique() == 2
    assert picked.equals(pick_users(orders.reverse(), 2, seed=7).sort("order_id"))


def test_recall_and_precision_by_hand():
    truth = pl.DataFrame({"user_id": [1, 1, 1, 1, 2], "product_id": [10, 11, 12, 13, 20]})
    recs = pl.DataFrame({"user_id": [1, 1], "product_id": [10, 99]})
    result = score_at_k(recs, truth, k=2)

    assert result["recall"] == pytest.approx((1 / 4 + 0) / 2)
    assert result["precision"] == pytest.approx((1 / 2 + 0) / 2)


def test_top_k_breaks_ties_by_product_id():
    rows = pl.DataFrame(
        {
            "user_id": [2, 1, 1, 1, 1],
            "product_id": [50, 30, 20, 10, 40],
            "score": [0.1, 0.5, 0.5, 0.5, 0.9],
        }
    )
    best = top_k(rows, ["score"], k=3)

    assert best["user_id"].to_list() == [1, 1, 1, 2]
    assert best["product_id"].to_list() == [40, 10, 20, 50]
    assert best.equals(top_k(rows.reverse(), ["score"], k=3))


def test_popular_gives_everyone_the_best_sellers():
    history = pl.DataFrame({"user_id": [1, 1, 2, 2, 3], "product_id": [10, 11, 10, 12, 11]})
    users = pl.DataFrame({"user_id": [2, 9]})

    assert popular(history, users, k=2).rows() == [(2, 10), (2, 11), (9, 10), (9, 11)]


def test_gap_comes_from_the_order_being_predicted(data_dir):
    assert build_gaps(load_orders(data_dir)).rows() == [(1, 21.0)]


@pytest.fixture
def history():
    schema = {
        "user_id": ORDER_TYPES["user_id"],
        "product_id": LINE_TYPES["product_id"],
        "order_number": ORDER_TYPES["order_number"],
    }
    rows = [(1, 10, 1), (1, 11, 1), (1, 10, 2), (1, 12, 2), (1, 12, 3), (2, 10, 1)]
    return pl.DataFrame(rows, schema=schema, orient="row")


@pytest.fixture
def gaps():
    schema = {"user_id": pl.UInt32, "days_since_prior_order": pl.Float32}
    return pl.DataFrame([(1, 7.0), (2, 30.0)], schema=schema, orient="row")


def test_product_stats_by_hand(history):
    assert product_stats(history).sort("product_id").rows() == [
        (10, 3 / 4, 1 / 2),
        (11, 1 / 4, 0.0),
        (12, 2 / 4, 1.0),
    ]


def test_features_for_a_three_order_history(history, gaps):
    features = build_features(history, gaps, product_stats(history), recent_orders=2)

    assert features.sort("user_id", "product_id").rows() == [
        (1, 10, 2, 2 / 3, 1 / 2, 1, 3, 5 / 3, 7.0, 3 / 4, 1 / 2),
        (1, 11, 1, 1 / 3, 0.0, 2, 3, 5 / 3, 7.0, 1 / 4, 0.0),
        (1, 12, 2, 2 / 3, 1.0, 0, 3, 5 / 3, 7.0, 2 / 4, 1.0),
        (2, 10, 1, 1.0, 1.0, 0, 1, 1.0, 30.0, 3 / 4, 1 / 2),
    ]


def test_one_shopper_gets_the_same_features_alone_or_in_a_crowd(history, gaps):
    stats = product_stats(history)
    everyone = build_features(history, gaps, stats).filter(pl.col("user_id") == 1)
    alone = build_features(history.filter(pl.col("user_id") == 1), gaps, stats)

    assert alone.sort("product_id").equals(everyone.sort("product_id"))


def test_buy_again_breaks_ties_by_latest_purchase(history, gaps):
    features = build_features(history, gaps, product_stats(history))

    best = buy_again(features, k=2)

    assert best["user_id"].to_list() == [1, 1, 2]
    assert best["product_id"].to_list() == [12, 10, 10]


def test_ceiling_only_counts_products_bought_before(history, gaps):
    features = build_features(history, gaps, product_stats(history))
    truth = pl.DataFrame(
        {"user_id": [1, 1, 2], "product_id": [11, 99, 98]},
        schema={"user_id": pl.UInt32, "product_id": pl.UInt32},
    )
    best = ceiling(features, truth, k=10)

    assert best["product_id"].to_list() == [11]
    assert score_at_k(best, truth, k=10)["recall"] == pytest.approx((1 / 2 + 0) / 2)


def test_labels_mark_only_products_in_the_final_order(history, gaps):
    features = build_features(history, gaps, product_stats(history))
    truth = pl.DataFrame(
        {"user_id": [1, 1, 2], "product_id": [12, 99, 11]},
        schema={"user_id": pl.UInt32, "product_id": pl.UInt32},
    )
    rows = add_labels(features, truth).sort("user_id", "product_id")

    assert rows["product_id"].to_list() == [10, 11, 12, 10]
    assert rows["bought"].to_list() == [0, 0, 1, 0]


@pytest.fixture
def labelled_rows():
    rng = np.random.default_rng(0)
    rows = pl.DataFrame({name: rng.random(4000) for name in FEATURES})
    return rows.with_columns(bought=(pl.col("buy_rate") > 0.7).cast(pl.Int8))


def test_model_learns_the_pattern_and_survives_saving(labelled_rows, tmp_path):
    fit, valid = labelled_rows.head(3000), labelled_rows.tail(1000)
    model = train(fit, valid, seed=7)
    scored = add_scores(valid, model)
    model.save_model(tmp_path / "model.txt")
    reloaded = add_scores(valid, lgb.Booster(model_file=tmp_path / "model.txt"))

    bought = scored.filter(pl.col("bought") == 1)["score"]
    skipped = scored.filter(pl.col("bought") == 0)["score"]
    assert bought.min() > skipped.max()
    assert reloaded["score"].to_list() == pytest.approx(scored["score"].to_list())


def test_training_twice_gives_the_same_model(labelled_rows):
    fit, valid = labelled_rows.head(3000), labelled_rows.tail(1000)
    first, second = (train(fit, valid, seed=7).model_to_string() for _ in range(2))

    assert first == second
