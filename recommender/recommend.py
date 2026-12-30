import lightgbm as lgb
import polars as pl

from recommender.baselines import top_k
from recommender.config import Config
from recommender.features import build_features
from recommender.model import add_scores

SHOPPER_ID = 1


def shopper_history(baskets: list[list[str]], catalogue: pl.DataFrame) -> pl.DataFrame:
    lines = pl.DataFrame(
        {"order_number": range(1, len(baskets) + 1), "name": baskets},
        schema={"order_number": pl.Int16, "name": pl.List(pl.String)},
    )
    return (
        lines.explode("name")
        .join(catalogue, on="name")
        .select(pl.lit(SHOPPER_ID, pl.UInt32).alias("user_id"), "product_id", "order_number")
    )


def reason(times_bought: int, user_orders: int, orders_since_last: int) -> str:
    bought = f"In {times_bought} of {user_orders} orders"
    if orders_since_last == 0:
        return f"{bought}, including the latest"
    if orders_since_last == 1:
        return f"{bought}, but not the latest"
    return f"{bought}, but not the latest {orders_since_last}"


def recommend(
    baskets: list[list[str]], days: int, catalogue: pl.DataFrame, model: lgb.Booster, cfg: Config
) -> pl.DataFrame:
    history = shopper_history(baskets, catalogue)
    gaps = pl.DataFrame(
        {"user_id": [SHOPPER_ID], "days_since_prior_order": [days]},
        schema={"user_id": pl.UInt32, "days_since_prior_order": pl.Float32},
    )
    features = build_features(history, gaps, catalogue.drop("name"), cfg.recent_orders)
    best = top_k(add_scores(features, model), ["score"], cfg.k)
    names = catalogue.select("product_id", "name")
    picks = best.join(names, on="product_id", how="left", maintain_order="left")
    facts = picks.select("times_bought", "user_orders", "orders_since_last").rows()
    return picks.select("name", "score").with_columns(
        reason=pl.Series([reason(*row) for row in facts], dtype=pl.String)
    )
