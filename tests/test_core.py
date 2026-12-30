import polars as pl

from recommender.data import split_of


def test_every_user_gets_one_repeatable_split():
    users = pl.DataFrame({"user_id": range(1, 101)})
    first = users.with_columns(split=split_of())
    second = users.reverse().with_columns(split=split_of()).sort("user_id")

    assert first.equals(second)
    assert dict(first["split"].value_counts().iter_rows()) == {"fit": 80, "valid": 10, "test": 10}
