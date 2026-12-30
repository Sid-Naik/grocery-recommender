import json
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from recommender.recommend import reason

ROOT = Path(__file__).parents[1]
SHOPPERS = json.loads((ROOT / "shoppers.json").read_text())


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()


def picks(app):
    return app.dataframe[0].value


def test_every_shopper_gets_ranked_suggestions(app):
    for who, shopper in SHOPPERS.items():
        app.selectbox[0].set_value(who).run()
        bought = {name for basket in shopper["baskets"] for name in basket}

        assert not app.exception
        assert len(picks(app)) == 10
        assert set(picks(app)["name"]) <= bought
        assert picks(app)["score"].is_monotonic_decreasing


def test_changing_the_last_order_changes_the_suggestions(app):
    before = picks(app)
    first = before["name"][0]
    last_order = app.multiselect[0]
    last_order.set_value([name for name in last_order.value if name != first]).run()

    assert not app.exception
    assert not picks(app).equals(before)


def test_changing_the_days_changes_the_chances(app):
    before = picks(app)
    app.slider[0].set_value(30).run()

    assert not picks(app).equals(before)


def test_clearing_the_last_order_asks_for_a_product(app):
    app.multiselect[0].set_value([]).run()

    assert not app.exception
    assert app.info[0].value == "Add at least one product to the last order."


def test_catalogue_is_complete_and_covers_every_shopper():
    catalogue = pl.read_parquet(ROOT / "artifacts" / "catalogue.parquet")
    names = {name for s in SHOPPERS.values() for basket in s["baskets"] for name in basket}

    assert catalogue["name"].is_unique().all()
    assert catalogue["product_id"].is_unique().all()
    assert sum(catalogue.null_count().row(0)) == 0
    assert names <= set(catalogue["name"])


def test_reasons_read_naturally():
    assert reason(9, 12, 0) == "In 9 of 12 orders, including the latest"
    assert reason(9, 12, 1) == "In 9 of 12 orders, but not the latest"
    assert reason(2, 12, 4) == "In 2 of 12 orders, but not the latest 4"
