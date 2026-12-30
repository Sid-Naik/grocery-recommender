import polars as pl


def top_k(rows: pl.DataFrame, by: list[str], k: int) -> pl.DataFrame:
    return (
        rows.sort("user_id", *by, "product_id", descending=[False, *[True] * len(by), False])
        .group_by("user_id", maintain_order=True)
        .head(k)
        .select("user_id", "product_id")
    )


def popular(history: pl.DataFrame, users: pl.DataFrame, k: int) -> pl.DataFrame:
    best_sellers = (
        history.group_by("product_id")
        .agg(pl.len().alias("times_bought"))
        .sort("times_bought", "product_id", descending=[True, False])
        .head(k)
        .select("product_id")
    )
    return users.join(best_sellers, how="cross")
