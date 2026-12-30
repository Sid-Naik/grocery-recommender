import json
from pathlib import Path

import lightgbm as lgb
import polars as pl
import streamlit as st

from recommender.config import Config
from recommender.recommend import recommend

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
REPO = "https://github.com/Sid-Naik/grocery-recommender"


@st.cache_resource
def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=ARTIFACTS / "model.txt")


@st.cache_data
def load_catalogue() -> pl.DataFrame:
    return pl.read_parquet(ARTIFACTS / "catalogue.parquet")


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def show_picks(baskets: list[list[str]], days: int, catalogue: pl.DataFrame) -> None:
    picks = recommend(baskets, days, catalogue, load_model(), Config())
    st.dataframe(
        picks.with_columns(pl.col("score") * 100),
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn("Product"),
            "score": st.column_config.ProgressColumn(
                "Chance", format="%.0f%%", min_value=0, max_value=100
            ),
            "reason": st.column_config.TextColumn("Why"),
        },
    )


def try_it(shoppers: dict, catalogue: pl.DataFrame) -> None:
    left, right = st.columns([2, 3], gap="large")
    with left:
        who = st.selectbox("Shopper", list(shoppers))
        *earlier, latest = shoppers[who]["baskets"]
        days = st.slider(
            "Days since their last order", 0, 30, shoppers[who]["days_since"], key=f"days-{who}"
        )
        edited = st.multiselect(
            "Their last order",
            catalogue["name"].sort().to_list(),
            default=latest,
            key=f"last-{who}",
            wrap=True,
        )
        with st.expander(f"{len(earlier)} earlier orders"):
            for number, basket in reversed(list(enumerate(earlier, start=1))):
                st.markdown(f"**Order {number}:** {', '.join(basket)}")
    with right:
        st.subheader("Most likely in their next order")
        if edited:
            show_picks([*earlier, edited], days, catalogue)
        else:
            st.info("Add at least one product to the last order.")


def how_well(metrics: dict) -> None:
    k, scores = metrics["k"], metrics["scores"]
    model, baseline = scores["LightGBM"]["recall"], scores["Buy again"]["recall"]
    st.subheader(f"The model finds {model:.1%} of the next order in {k} suggestions")
    st.write(
        f"Suggesting each shopper's most frequent purchases finds {baseline:.1%}. "
        f"Both were scored on {metrics['test_users']:,} shoppers the model never saw."
    )
    st.dataframe(
        [
            {"Method": name, "recall": 100 * s["recall"], "precision": 100 * s["precision"]}
            for name, s in scores.items()
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "recall": st.column_config.NumberColumn(f"Recall@{k}", format="%.1f%%"),
            "precision": st.column_config.NumberColumn(f"Precision@{k}", format="%.1f%%"),
        },
    )
    st.markdown(
        f"- **Recall@{k}** is the share of the next order found in the {k} suggestions. "
        f"**Precision@{k}** is the share of the {k} suggestions that were bought.\n"
        "- **Ceiling** is a perfect ranking of products the shopper has bought before.\n"
        "- The app never suggests a product the shopper hasn't bought."
    )
    st.markdown(
        f"[Code on GitHub]({REPO}). Trained on the Instacart Online Grocery Shopping "
        "Dataset 2017. The shoppers in this app are made up."
    )


st.set_page_config(page_title="Grocery recommender", page_icon="🛒", layout="wide")
st.title("Grocery recommender")
st.write("Pick a made-up shopper, change their last order, and watch the suggestions change.")

try_tab, results_tab = st.tabs(["Try it", "How well it works"])
with try_tab:
    try_it(load_json(ROOT / "shoppers.json"), load_catalogue())
with results_tab:
    how_well(load_json(ARTIFACTS / "metrics.json"))
