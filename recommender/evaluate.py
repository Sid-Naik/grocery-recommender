import polars as pl


def score_at_k(recs: pl.DataFrame, truth: pl.DataFrame, k: int) -> dict[str, float]:
    size = truth.group_by("user_id").agg(pl.len().alias("size"))
    hits = (
        recs.join(truth, on=["user_id", "product_id"])
        .group_by("user_id")
        .agg(pl.len().alias("hits"))
    )
    per_user = (
        size.join(hits, on="user_id", how="left")
        .with_columns(pl.col("hits").fill_null(0))
        .sort("user_id")
    )
    return {
        "recall": per_user.select((pl.col("hits") / pl.col("size")).mean()).item(),
        "precision": per_user.select((pl.col("hits") / k).mean()).item(),
    }
