from pathlib import Path

import polars as pl

ORDER_TYPES = {
    "order_id": pl.UInt32,
    "user_id": pl.UInt32,
    "eval_set": pl.String,
    "order_number": pl.Int16,
    "days_since_prior_order": pl.Float32,
}
LINE_TYPES = {"order_id": pl.UInt32, "product_id": pl.UInt32}


def read_columns(path: Path, types: dict[str, type[pl.DataType]]) -> pl.DataFrame:
    return pl.read_csv(path, columns=list(types), schema_overrides=types)


def load_orders(data_dir: Path) -> pl.DataFrame:
    orders = read_columns(data_dir / "orders.csv", ORDER_TYPES)
    labelled = orders.filter(pl.col("eval_set") == "train").select("user_id")
    return orders.join(labelled, on="user_id", how="semi")


def load_lines(data_dir: Path, part: str) -> pl.DataFrame:
    return read_columns(data_dir / f"order_products__{part}.csv", LINE_TYPES)


def pick_users(orders: pl.DataFrame, count: int, seed: int) -> pl.DataFrame:
    users = orders.select("user_id").unique().sort("user_id")
    chosen = users.sample(min(count, users.height), seed=seed)
    return orders.join(chosen, on="user_id", how="semi")


def build_history(orders: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame:
    past = orders.filter(pl.col("eval_set") == "prior")
    return lines.join(past, on="order_id").select("user_id", "product_id", "order_number")


def build_truth(orders: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame:
    final = orders.filter(pl.col("eval_set") == "train")
    return lines.join(final, on="order_id").select("user_id", "product_id")


def build_gaps(orders: pl.DataFrame) -> pl.DataFrame:
    final = orders.filter(pl.col("eval_set") == "train")
    return final.select("user_id", "days_since_prior_order")


def split_of() -> pl.Expr:
    bucket = pl.col("user_id") % 10
    return (
        pl.when(bucket < 8)
        .then(pl.lit("fit"))
        .when(bucket == 8)
        .then(pl.lit("valid"))
        .otherwise(pl.lit("test"))
    )
