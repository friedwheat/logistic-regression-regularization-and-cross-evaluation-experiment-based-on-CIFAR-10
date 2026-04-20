from __future__ import annotations

import argparse

from exp3_lr_project.data_utils import DEFAULT_FEATURE_NAME, prepare_dataset
from exp3_lr_project.experiments import (
    feature_summary,
    run_reduction_experiments,
    run_regularization_experiments,
)
from exp3_lr_project.io_utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete experiment 3 project.")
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
    parser.add_argument("--pca-components", type=int, nargs="+", default=[16, 32, 64, 128])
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

    reg_summary = run_regularization_experiments(
        bundle=bundle,
        results_dir=args.results_dir,
        c_values=[float(value) for value in args.c_values],
        cv_splits=args.cv_folds,
        max_iter=args.max_iter,
        noise_type=args.noise_type,
        noise_level=args.noise_level,
        random_state=args.seed,
    )

    best_penalty = reg_summary["best_clean_model"]["penalty"]
    best_c = reg_summary["best_clean_model"]["C"]
    if best_penalty == "none":
        penalty_value = None
        c_value = None
    else:
        penalty_value = best_penalty
        c_value = None if best_c == "" else float(best_c)

    reduction_summary = run_reduction_experiments(
        bundle=bundle,
        results_dir=args.results_dir,
        base_penalty=penalty_value,
        base_c=c_value,
        pca_components=[int(value) for value in args.pca_components],
        cv_splits=args.cv_folds,
        max_iter=args.max_iter,
        random_state=args.seed,
    )

    final_summary = {
        "feature_summary": feature_summary(bundle),
        "regularization_summary": reg_summary,
        "reduction_summary": reduction_summary,
    }
    write_json(final_summary, f"{args.results_dir}/exp3_summary.json")

    print("Experiment 3 full run finished.")
    print("Best clean model:", reg_summary["best_clean_model"])
    print("Best reduction model:", reduction_summary["best_reduction_model"])


if __name__ == "__main__":
    main()
