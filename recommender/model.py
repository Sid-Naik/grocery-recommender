import lightgbm as lgb
import numpy as np
import polars as pl

from recommender.features import FEATURES

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
MAX_TREES = 500
PATIENCE = 20


def add_labels(features: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    bought = truth.with_columns(bought=pl.lit(1, pl.Int8))
    return features.join(bought, on=["user_id", "product_id"], how="left").with_columns(
        pl.col("bought").fill_null(0)
    )


def to_matrix(rows: pl.DataFrame) -> np.ndarray:
    return rows.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()


def train(fit: pl.DataFrame, valid: pl.DataFrame, seed: int) -> lgb.Booster:
    fit_set = lgb.Dataset(to_matrix(fit), fit["bought"].to_numpy(), feature_name=FEATURES)
    valid_set = fit_set.create_valid(to_matrix(valid), valid["bought"].to_numpy())
    return lgb.train(
        {**PARAMS, "seed": seed},
        fit_set,
        num_boost_round=MAX_TREES,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )


def add_scores(rows: pl.DataFrame, model: lgb.Booster) -> pl.DataFrame:
    return rows.with_columns(score=pl.Series(model.predict(to_matrix(rows))))
