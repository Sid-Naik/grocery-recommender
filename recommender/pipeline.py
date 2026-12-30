import argparse

from recommender.baselines import buy_again, ceiling, popular
from recommender.config import Config
from recommender.data import (
    build_gaps,
    build_history,
    build_truth,
    load_lines,
    load_orders,
    pick_users,
    split_of,
)
from recommender.evaluate import score_at_k
from recommender.features import build_features, product_stats


def run(cfg: Config) -> dict[str, dict[str, float]]:
    orders = load_orders(cfg.data_dir)
    if cfg.sample_users is not None:
        orders = pick_users(orders, cfg.sample_users, cfg.seed)

    history = build_history(orders, load_lines(cfg.data_dir, "prior"))
    truth = build_truth(orders, load_lines(cfg.data_dir, "train"))
    features = build_features(
        history, build_gaps(orders), product_stats(history), cfg.recent_orders
    )

    test_features = features.filter(split_of() == "test")
    test_truth = truth.filter(split_of() == "test")
    test_users = test_truth.select("user_id").unique()

    recommendations = {
        "Most popular": popular(history, test_users, cfg.k),
        "Buy again": buy_again(test_features, cfg.k),
        "Ceiling": ceiling(test_features, test_truth, cfg.k),
    }
    return {name: score_at_k(recs, test_truth, cfg.k) for name, recs in recommendations.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-users", type=int)
    cfg = Config(sample_users=parser.parse_args().sample_users)

    print(f"{'':<14}{f'Recall@{cfg.k}':>14}{f'Precision@{cfg.k}':>14}{'Users':>9}")
    for name, scores in run(cfg).items():
        print(
            f"{name:<14}{scores['recall']:>14.4f}{scores['precision']:>14.4f}{scores['users']:>9,}"
        )


if __name__ == "__main__":
    main()
