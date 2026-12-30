import polars as pl
import pytest

from recommender.baselines import popular, top_k
from recommender.data import (
    build_history,
    build_truth,
    load_lines,
    load_orders,
    pick_users,
    split_of,
)
from recommender.evaluate import score_at_k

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
    assert result["users"] == 2


def test_top_k_breaks_ties_by_product_id():
    rows = pl.DataFrame(
        {
            "user_id": [2, 1, 1, 1, 1],
            "product_id": [50, 30, 20, 10, 40],
            "score": [0.1, 0.5, 0.5, 0.5, 0.9],
        }
    )
    expected = [(1, 40), (1, 10), (1, 20), (2, 50)]

    assert top_k(rows, ["score"], k=3).rows() == expected
    assert top_k(rows.reverse(), ["score"], k=3).rows() == expected


def test_popular_gives_everyone_the_best_sellers():
    history = pl.DataFrame({"user_id": [1, 1, 2, 2, 3], "product_id": [10, 11, 10, 12, 11]})
    users = pl.DataFrame({"user_id": [2, 9]})

    assert popular(history, users, k=2).rows() == [(2, 10), (2, 11), (9, 10), (9, 11)]
