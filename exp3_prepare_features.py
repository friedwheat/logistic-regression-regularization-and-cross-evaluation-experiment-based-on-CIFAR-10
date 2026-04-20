from __future__ import annotations

import argparse
from pathlib import Path

from exp3_lr_project.data_utils import ALL_FEATURE_NAMES, build_feature_cache
from exp3_lr_project.io_utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CIFAR-10 feature cache for experiment 3.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/cifar-10-batches-py",
        help="Directory that contains CIFAR-10 python batches.",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default="results/exp3/feature_cache.npz",
        help="Compressed npz file used by experiment 3 scripts.",
    )
    parser.add_argument("--train-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = build_feature_cache(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
        feature_names=ALL_FEATURE_NAMES,
    )

    summary = {
        "cache_path": str(cache_path),
        "train_per_class": args.train_per_class,
        "test_per_class": args.test_per_class,
        "seed": args.seed,
        "feature_names": list(ALL_FEATURE_NAMES),
    }
    write_json(summary, Path(args.cache_path).with_suffix(".summary.json"))

    print(f"Feature cache created: {cache_path}")
    print("Available features:", ", ".join(ALL_FEATURE_NAMES))


if __name__ == "__main__":
    main()
