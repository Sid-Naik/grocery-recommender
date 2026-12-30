import argparse
import json

import lightgbm as lgb

from recommender.baselines import buy_again, ceiling, popular, top_k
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
from recommender.model import add_labels, add_scores, train


def run(cfg: Config) -> tuple[lgb.Booster, dict]:
    orders = load_orders(cfg.data_dir)
    if cfg.sample_users is not None:
        orders = pick_users(orders, cfg.sample_users, cfg.seed)

    history = build_history(orders, load_lines(cfg.data_dir, "prior"))
    truth = build_truth(orders, load_lines(cfg.data_dir, "train"))
    features = build_features(
        history, build_gaps(orders), product_stats(history), cfg.recent_orders
    )
    rows = add_labels(features, truth).sort("user_id", "product_id")

    fit, valid, test = (rows.filter(split_of() == name) for name in ("fit", "valid", "test"))
    test_truth = truth.filter(split_of() == "test")
    test_users = test_truth.select("user_id").unique()
    model = train(fit, valid, cfg.seed)

    recommendations = {
        "Most popular": popular(history, test_users, cfg.k),
        "Buy again": buy_again(test, cfg.k),
        "LightGBM": top_k(add_scores(test, model), ["score"], cfg.k),
        "Ceiling": ceiling(test, test_truth, cfg.k),
    }
    metrics = {
        "k": cfg.k,
        "test_users": test_users.height,
        "trees": model.best_iteration,
        "bought_share": rows["bought"].mean(),
        "scores": {
            name: score_at_k(recs, test_truth, cfg.k) for name, recs in recommendations.items()
        },
    }
    return model, metrics


def show(metrics: dict) -> None:
    k = metrics["k"]
    print(f"{'':<14}{f'Recall@{k}':>14}{f'Precision@{k}':>14}")
    for name, scores in metrics["scores"].items():
        print(f"{name:<14}{scores['recall']:>14.4f}{scores['precision']:>14.4f}")
    print(f"\n{metrics['test_users']:,} test users, {metrics['trees']} trees")
    print(f"{metrics['bought_share']:.1%} of candidate rows were bought in the final order")


def save(cfg: Config, model: lgb.Booster, metrics: dict) -> None:
    cfg.artifacts_dir.mkdir(exist_ok=True)
    model.save_model(cfg.artifacts_dir / "model.txt")
    (cfg.artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-users", type=int)
    cfg = Config(sample_users=parser.parse_args().sample_users)

    model, metrics = run(cfg)
    show(metrics)
    if cfg.sample_users is None:
        save(cfg, model, metrics)


if __name__ == "__main__":
    main()
