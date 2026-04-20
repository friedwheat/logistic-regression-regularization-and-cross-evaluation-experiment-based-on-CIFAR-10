from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp3_lr_project.data_utils import DEFAULT_FEATURE_NAME, prepare_dataset
from exp3_lr_project.experiments import feature_summary, run_reduction_experiments
from exp3_lr_project.io_utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run experiment 3 raw/PCA/LDA comparison.")
    parser.add_argument("--data-dir", type=str, default="data/cifar-10-batches-py")
    parser.add_argument("--cache-path", type=str, default="results/exp3/feature_cache.npz")
    parser.add_argument("--results-dir", type=str, default="results/exp3")
    parser.add_argument("--feature-name", type=str, default=DEFAULT_FEATURE_NAME)
    parser.add_argument("--train-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--penalty", type=str, default="l2", choices=["none", "l1", "l2"])
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--pca-components", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument(
        "--base-from-summary",
        type=str,
        default="results/exp3/regularization/regularization_summary.json",
        help="Optional summary json produced by exp3_regularization.py.",
    )
    return parser.parse_args()


def load_base_model(summary_path: str, penalty: str, c_value: float) -> tuple[str | None, float | None]:
    path = Path(summary_path)
    if not path.is_file():
        return (None if penalty == "none" else penalty, None if penalty == "none" else c_value)

    with path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    best_model = summary.get("best_clean_model", {})
    best_penalty = best_model.get("penalty", penalty)
    best_c = best_model.get("C", c_value)

    if best_penalty == "none":
        return None, None
    return best_penalty, None if best_c == "" else float(best_c)


def main() -> None:
    args = parse_args()
    bundle = prepare_dataset(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        feature_name=args.feature_name,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
        rebuild_cache=args.rebuild_cache,
    )
    write_json(feature_summary(bundle), f"{args.results_dir}/feature_summary.json")

    base_penalty, base_c = load_base_model(args.base_from_summary, args.penalty, args.C)
    summary = run_reduction_experiments(
        bundle=bundle,
        results_dir=args.results_dir,
        base_penalty=base_penalty,
        base_c=base_c,
        pca_components=[int(value) for value in args.pca_components],
        cv_splits=args.cv_folds,
        max_iter=args.max_iter,
        random_state=args.seed,
    )
    print("Reduction experiments finished.")
    print("Best reduction model:", summary["best_reduction_model"])


if __name__ == "__main__":
    main()
