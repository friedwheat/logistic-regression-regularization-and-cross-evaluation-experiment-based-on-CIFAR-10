"""High-level experiment runners for experiment 3."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data_utils import DatasetBundle, make_noisy_feature_bundle
from .io_utils import write_csv, write_json
from .modeling import evaluate_estimator, tune_regularization
from .plotting import (
    plot_confusion_matrix,
    plot_grouped_accuracy,
    plot_image_preview,
    plot_noise_comparison,
    plot_tuning_curve,
)


def feature_summary(bundle: DatasetBundle) -> dict[str, Any]:
    return {
        "feature_name": bundle.feature_name,
        "feature_dim": bundle.feature_dim,
        "train_shape": list(bundle.X_train.shape),
        "test_shape": list(bundle.X_test.shape),
        "num_classes": int(len(np.unique(bundle.y_train))),
        "label_names": bundle.label_names,
    }


def run_regularization_experiments(
    bundle: DatasetBundle,
    results_dir: str | Path,
    c_values: list[float],
    cv_splits: int,
    max_iter: int,
    noise_type: str,
    noise_level: float,
    random_state: int,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    reg_dir = results_dir / "regularization"
    reg_dir.mkdir(parents=True, exist_ok=True)

    baseline_specs = [
        {"name": "lr_none", "penalty": None, "C": None},
        {"name": "lr_l2_default", "penalty": "l2", "C": 1.0},
        {"name": "lr_l1_default", "penalty": "l1", "C": 1.0},
    ]

    baseline_evals = []
    for spec in baseline_specs:
        baseline_evals.append(
            evaluate_estimator(
                name=spec["name"],
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_test=bundle.X_test,
                y_test=bundle.y_test,
                label_names=bundle.label_names,
                penalty=spec["penalty"],
                C=spec["C"],
                cv_splits=cv_splits,
                max_iter=max_iter,
                random_state=random_state,
            )
        )

    baseline_rows = [item["row"] for item in baseline_evals]
    write_csv(baseline_rows, reg_dir / "baseline_comparison.csv")
    write_json(baseline_rows, reg_dir / "baseline_comparison.json")
    plot_grouped_accuracy(
        baseline_rows,
        title=f"Experiment 3 baseline comparison ({bundle.feature_name})",
        output_path=reg_dir / "baseline_comparison.png",
    )

    tuned_l2 = tune_regularization(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test=bundle.X_test,
        y_test=bundle.y_test,
        label_names=bundle.label_names,
        penalty="l2",
        c_values=c_values,
        cv_splits=cv_splits,
        max_iter=max_iter,
        random_state=random_state,
    )
    tuned_l1 = tune_regularization(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test=bundle.X_test,
        y_test=bundle.y_test,
        label_names=bundle.label_names,
        penalty="l1",
        c_values=c_values,
        cv_splits=cv_splits,
        max_iter=max_iter,
        random_state=random_state,
    )

    write_csv(tuned_l2["grid_rows"], reg_dir / "l2_tuning_curve.csv")
    write_csv(tuned_l1["grid_rows"], reg_dir / "l1_tuning_curve.csv")
    plot_tuning_curve(
        tuned_l2["grid_rows"],
        title="L2 regularization tuning",
        output_path=reg_dir / "l2_tuning_curve.png",
    )
    plot_tuning_curve(
        tuned_l1["grid_rows"],
        title="L1 regularization tuning",
        output_path=reg_dir / "l1_tuning_curve.png",
    )

    final_clean_evals = [baseline_evals[0], tuned_l2, tuned_l1]
    final_clean_rows = [item["row"] if "row" in item else item["best_row"] for item in final_clean_evals]
    write_csv(final_clean_rows, reg_dir / "final_clean_models.csv")
    write_json(final_clean_rows, reg_dir / "final_clean_models.json")
    plot_grouped_accuracy(
        final_clean_rows,
        title="Clean-data comparison after regularization tuning",
        output_path=reg_dir / "final_clean_models.png",
    )

    clean_reports = {
        "lr_none": baseline_evals[0]["classification_report"],
        "lr_l2_best": tuned_l2["classification_report"],
        "lr_l1_best": tuned_l1["classification_report"],
    }
    write_json(clean_reports, reg_dir / "classification_reports_clean.json")

    best_clean = max(final_clean_evals, key=lambda item: (item["row"]["cv_mean"] if "row" in item else item["best_row"]["cv_mean"]))
    best_clean_row = best_clean["row"] if "row" in best_clean else best_clean["best_row"]
    best_clean_cm = best_clean["confusion_matrix"]
    plot_confusion_matrix(
        best_clean_cm,
        bundle.label_names,
        title=f"Best clean model confusion matrix ({best_clean_row['name']})",
        output_path=reg_dir / "best_clean_confusion_matrix.png",
    )

    noisy_bundle = make_noisy_feature_bundle(
        bundle=bundle,
        noise_type=noise_type,
        noise_level=noise_level,
        seed=random_state + 17,
    )
    plot_image_preview(
        clean_rgb=bundle.test_rgb[0],
        noisy_rgb=noisy_bundle.test_rgb[0],
        title=f"Noise preview ({noise_type}, level={noise_level})",
        output_path=reg_dir / "noise_preview.png",
    )

    noisy_specs = [
        {"name": "lr_none", "penalty": None, "C": None},
        {"name": "lr_l2_best", "penalty": "l2", "C": float(tuned_l2["best_row"]["C"])},
        {"name": "lr_l1_best", "penalty": "l1", "C": float(tuned_l1["best_row"]["C"])},
    ]
    noisy_evals = []
    for spec in noisy_specs:
        noisy_evals.append(
            evaluate_estimator(
                name=spec["name"],
                X_train=noisy_bundle.X_train,
                y_train=noisy_bundle.y_train,
                X_test=noisy_bundle.X_test,
                y_test=noisy_bundle.y_test,
                label_names=noisy_bundle.label_names,
                penalty=spec["penalty"],
                C=spec["C"],
                cv_splits=cv_splits,
                max_iter=max_iter,
                random_state=random_state,
            )
        )

    noisy_rows = [item["row"] for item in noisy_evals]
    write_csv(noisy_rows, reg_dir / "noise_comparison.csv")
    write_json(noisy_rows, reg_dir / "noise_comparison.json")
    plot_noise_comparison(
        clean_rows=final_clean_rows,
        noisy_rows=noisy_rows,
        title=f"Noise robustness comparison ({noise_type}, level={noise_level})",
        output_path=reg_dir / "noise_comparison.png",
    )

    summary = {
        "feature_name": bundle.feature_name,
        "feature_dim": bundle.feature_dim,
        "c_values": c_values,
        "cv_splits": cv_splits,
        "noise_type": noise_type,
        "noise_level": noise_level,
        "best_clean_model": best_clean_row,
        "best_l2_model": tuned_l2["best_row"],
        "best_l1_model": tuned_l1["best_row"],
    }
    write_json(summary, reg_dir / "regularization_summary.json")
    return summary


def run_reduction_experiments(
    bundle: DatasetBundle,
    results_dir: str | Path,
    base_penalty: str | None,
    base_c: float | None,
    pca_components: list[int],
    cv_splits: int,
    max_iter: int,
    random_state: int,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    reduction_dir = results_dir / "reduction"
    reduction_dir.mkdir(parents=True, exist_ok=True)

    evaluations = []
    evaluations.append(
        evaluate_estimator(
            name="raw",
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_test=bundle.X_test,
            y_test=bundle.y_test,
            label_names=bundle.label_names,
            penalty=base_penalty,
            C=base_c,
            cv_splits=cv_splits,
            max_iter=max_iter,
            random_state=random_state,
            reduction="none",
        )
    )

    valid_pca_components = []
    max_dim = bundle.X_train.shape[1]
    for value in sorted(set(int(component) for component in pca_components)):
        if 1 <= value < max_dim:
            valid_pca_components.append(value)

    for component in valid_pca_components:
        evaluations.append(
            evaluate_estimator(
                name=f"pca_{component}",
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_test=bundle.X_test,
                y_test=bundle.y_test,
                label_names=bundle.label_names,
                penalty=base_penalty,
                C=base_c,
                cv_splits=cv_splits,
                max_iter=max_iter,
                random_state=random_state,
                reduction="pca",
                n_components=component,
            )
        )

    lda_components = min(int(len(np.unique(bundle.y_train)) - 1), int(bundle.X_train.shape[1]))
    if lda_components >= 1:
        evaluations.append(
            evaluate_estimator(
                name=f"lda_{lda_components}",
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_test=bundle.X_test,
                y_test=bundle.y_test,
                label_names=bundle.label_names,
                penalty=base_penalty,
                C=base_c,
                cv_splits=cv_splits,
                max_iter=max_iter,
                random_state=random_state,
                reduction="lda",
                n_components=lda_components,
            )
        )

    rows = [item["row"] for item in evaluations]
    write_csv(rows, reduction_dir / "reduction_comparison.csv")
    write_json(rows, reduction_dir / "reduction_comparison.json")
    plot_grouped_accuracy(
        rows,
        title=f"Raw vs PCA vs LDA ({bundle.feature_name})",
        output_path=reduction_dir / "reduction_comparison.png",
    )

    best_eval = max(evaluations, key=lambda item: item["row"]["cv_mean"])
    plot_confusion_matrix(
        best_eval["confusion_matrix"],
        bundle.label_names,
        title=f"Best reduction model confusion matrix ({best_eval['row']['name']})",
        output_path=reduction_dir / "best_reduction_confusion_matrix.png",
    )
    write_json(best_eval["classification_report"], reduction_dir / "best_reduction_report.json")

    summary = {
        "feature_name": bundle.feature_name,
        "feature_dim": bundle.feature_dim,
        "base_penalty": "none" if base_penalty is None else base_penalty,
        "base_c": base_c,
        "pca_components": valid_pca_components,
        "best_reduction_model": best_eval["row"],
    }
    write_json(summary, reduction_dir / "reduction_summary.json")
    return summary
