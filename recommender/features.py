import polars as pl

FEATURES = [
    "times_bought",
    "buy_rate",
    "recent_rate",
    "orders_since_last",
    "user_orders",
    "basket_size",
    "days_since_prior_order",
    "product_share",
    "product_reorder_rate",
]


def product_stats(history: pl.DataFrame) -> pl.DataFrame:
    orders_per_user = history.group_by("user_id").agg(pl.col("order_number").max())
    total_orders = orders_per_user["order_number"].sum()
    return (
        history.group_by("product_id", "user_id")
        .agg(pl.len().alias("times_bought"))
        .group_by("product_id")
        .agg(
            product_share=pl.col("times_bought").sum() / total_orders,
            product_reorder_rate=(pl.col("times_bought") > 1).mean(),
        )
    )


def build_features(
    history: pl.DataFrame, gaps: pl.DataFrame, stats: pl.DataFrame, recent_orders: int = 5
) -> pl.DataFrame:
    users = history.group_by("user_id").agg(
        user_orders=pl.col("order_number").max(),
        basket_size=pl.len() / pl.col("order_number").max(),
    )
    is_recent = pl.col("order_number") > pl.col("user_orders") - recent_orders
    purchases = (
        history.join(users.select("user_id", "user_orders"), on="user_id")
        .group_by("user_id", "product_id")
        .agg(
            times_bought=pl.len(),
            recent_times=is_recent.sum(),
            last_order=pl.col("order_number").max(),
        )
    )
    return (
        purchases.join(users, on="user_id")
        .join(gaps, on="user_id", how="left")
        .join(stats, on="product_id", how="left")
        .with_columns(
            buy_rate=pl.col("times_bought") / pl.col("user_orders"),
            recent_rate=pl.col("recent_times")
            / pl.min_horizontal("user_orders", pl.lit(recent_orders)),
            orders_since_last=pl.col("user_orders") - pl.col("last_order"),
        )
        .select("user_id", "product_id", *FEATURES)
    )
