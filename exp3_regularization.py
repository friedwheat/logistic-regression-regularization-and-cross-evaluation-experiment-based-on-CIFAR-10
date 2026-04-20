from __future__ import annotations

import argparse

from exp3_lr_project.data_utils import DEFAULT_FEATURE_NAME, prepare_dataset
from exp3_lr_project.experiments import feature_summary, run_regularization_experiments
from exp3_lr_project.io_utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run experiment 3 regularization and noise analysis.")
    parser.add_argument("--data-dir", type=str, default="data/cifar-10-batches-py")
    parser.add_argument("--cache-path", type=str, default="results/exp3/feature_cache.npz")
    parser.add_argument("--results-dir", type=str, default="results/exp3")
    parser.add_argument("--feature-name", type=str, default=DEFAULT_FEATURE_NAME)
    parser.add_argument("--train-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--noise-type", type=str, default="gaussian", choices=["none", "gaussian", "uniform", "salt_pepper"])
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    return parser.parse_args()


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
    summary = run_regularization_experiments(
        bundle=bundle,
        results_dir=args.results_dir,
        c_values=[float(value) for value in args.c_values],
        cv_splits=args.cv_folds,
        max_iter=args.max_iter,
        noise_type=args.noise_type,
        noise_level=args.noise_level,
        random_state=args.seed,
    )
    print("Regularization experiments finished.")
    print("Best clean model:", summary["best_clean_model"])


if __name__ == "__main__":
    main()
