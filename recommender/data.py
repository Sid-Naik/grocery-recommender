import polars as pl


def split_of() -> pl.Expr:
    bucket = pl.col("user_id") % 10
    return (
        pl.when(bucket < 8)
        .then(pl.lit("fit"))
        .when(bucket == 8)
        .then(pl.lit("valid"))
        .otherwise(pl.lit("test"))
    )
