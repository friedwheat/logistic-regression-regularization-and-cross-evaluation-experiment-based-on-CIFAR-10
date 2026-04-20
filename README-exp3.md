# Experiment 3 Python Project

This project extends the existing experiment 2 repository and reuses its CIFAR-10 workflow:

- CIFAR-10 pickle loading
- class-balanced subset sampling
- image reconstruction from 3072-d vectors
- grayscale resizing and feature flattening

The reusable logic was adapted from `cifar10_subset_viewer.py` and reorganized into a small package for experiment 3.

## Project layout

- `exp3_lr_project/data_utils.py`: CIFAR-10 loading, subset building, feature cache, noise injection
- `exp3_lr_project/modeling.py`: Logistic Regression, cross validation, tuning, evaluation
- `exp3_lr_project/plotting.py`: plots for clean/noisy/reduction comparisons
- `exp3_lr_project/experiments.py`: high-level experiment runners
- `exp3_prepare_features.py`: build a reusable feature cache
- `exp3_regularization.py`: no-regularization vs L1 vs L2, parameter tuning, noise analysis
- `exp3_reduction.py`: raw features vs PCA vs LDA
- `exp3_full_run.py`: run the whole experiment 3 pipeline

## Install dependencies

```bash
python -m pip install -r requirements-exp3.txt
```

## Recommended quick start

Prepare the cached feature file:

```bash
python exp3_prepare_features.py
```

Run the complete experiment 3 workflow:

```bash
python exp3_full_run.py --feature-name gray_24x24
```

## Useful options

- `--feature-name`: one of `gray_4x4`, `gray_8x8`, `gray_12x12`, `gray_16x16`, `gray_24x24`, `gray_32x32`, `color_32x32x3`
- `--cv-folds`: cross-validation fold count, default `5`
- `--c-values`: regularization search grid, default `0.01 0.1 1 10 100`
- `--noise-type`: `none`, `gaussian`, `uniform`, `salt_pepper`
- `--noise-level`: noise strength, default `0.08`
- `--pca-components`: representative PCA dimensions, default `16 32 64 128`

## Output files

By default all experiment 3 outputs go to `results/exp3/`:

- `feature_cache.npz`
- `feature_summary.json`
- `regularization/`
- `reduction/`
- `exp3_summary.json`

## Suggested report mapping

- Logistic Regression baseline and L1/L2 comparison:
  use `results/exp3/regularization/final_clean_models.csv` and `baseline_comparison.png`
- Cross-validation parameter selection:
  use `l1_tuning_curve.png` and `l2_tuning_curve.png`
- Noise robustness:
  use `noise_comparison.png`
- Raw vs PCA vs LDA:
  use `results/exp3/reduction/reduction_comparison.csv` and `reduction_comparison.png`
