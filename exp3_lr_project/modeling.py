"""Model construction and evaluation helpers for experiment 3."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_cv(n_splits: int, random_state: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_logistic_pipeline(
    penalty: str | None,
    C: float | None,
    reduction: str = "none",
    n_components: int | None = None,
    max_iter: int = 5000,
    random_state: int = 42,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]

    if reduction == "pca":
        steps.append(("reducer", PCA(n_components=n_components, random_state=random_state)))
    elif reduction == "lda":
        steps.append(("reducer", LinearDiscriminantAnalysis(n_components=n_components)))
    elif reduction != "none":
        raise ValueError(f"Unsupported reduction mode: {reduction}")

    logistic_kwargs: dict[str, Any] = {
        "max_iter": max_iter,
        "random_state": random_state,
    }
    if penalty is None:
        logistic_kwargs["solver"] = "lbfgs"
    elif penalty == "l1":
        logistic_kwargs["solver"] = "saga"
        logistic_kwargs["C"] = C
        logistic_kwargs["l1_ratio"] = 1.0
    elif penalty == "l2":
        logistic_kwargs["solver"] = "lbfgs"
        logistic_kwargs["C"] = C
        logistic_kwargs["l1_ratio"] = 0.0
    else:
        raise ValueError(f"Unsupported penalty: {penalty}")

    steps.append(("clf", LogisticRegression(**logistic_kwargs)))
    return Pipeline(steps)


def coefficient_sparsity(estimator: Pipeline, threshold: float = 1e-8) -> float:
    clf = estimator.named_steps["clf"]
    coef = np.asarray(clf.coef_)
    return float(np.mean(np.abs(coef) <= threshold))


def evaluate_estimator(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_names: list[str],
    penalty: str | None,
    C: float | None,
    cv_splits: int,
    max_iter: int,
    random_state: int,
    reduction: str = "none",
    n_components: int | None = None,
) -> dict[str, Any]:
    estimator = build_logistic_pipeline(
        penalty=penalty,
        C=C,
        reduction=reduction,
        n_components=n_components,
        max_iter=max_iter,
        random_state=random_state,
    )
    cv = make_cv(n_splits=cv_splits, random_state=random_state)
    cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    row = {
        "name": name,
        "penalty": penalty if penalty is not None else "none",
        "C": "" if C is None else float(C),
        "reduction": reduction,
        "n_components": "" if n_components is None else int(n_components),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std(ddof=0)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "sparsity": coefficient_sparsity(estimator),
    }
    return {
        "row": row,
        "estimator": estimator,
        "confusion_matrix": cm,
        "classification_report": report,
        "cv_scores": cv_scores,
    }


def tune_regularization(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_names: list[str],
    penalty: str,
    c_values: list[float],
    cv_splits: int,
    max_iter: int,
    random_state: int,
) -> dict[str, Any]:
    if penalty not in {"l1", "l2"}:
        raise ValueError("tune_regularization only supports 'l1' and 'l2'.")

    base_estimator = build_logistic_pipeline(
        penalty=penalty,
        C=c_values[0],
        reduction="none",
        n_components=None,
        max_iter=max_iter,
        random_state=random_state,
    )
    cv = make_cv(n_splits=cv_splits, random_state=random_state)
    grid = GridSearchCV(
        estimator=base_estimator,
        param_grid={"clf__C": c_values},
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    grid.fit(X_train, y_train)

    grid_rows = []
    for mean_score, std_score, c_value in zip(
        grid.cv_results_["mean_test_score"],
        grid.cv_results_["std_test_score"],
        grid.cv_results_["param_clf__C"],
    ):
        grid_rows.append(
            {
                "penalty": penalty,
                "C": float(c_value),
                "cv_mean": float(mean_score),
                "cv_std": float(std_score),
            }
        )

    best_estimator = grid.best_estimator_
    y_pred = best_estimator.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    best_row = {
        "name": f"lr_{penalty}_best",
        "penalty": penalty,
        "C": float(grid.best_params_["clf__C"]),
        "reduction": "none",
        "n_components": "",
        "cv_mean": float(grid.best_score_),
        "cv_std": float(grid.cv_results_["std_test_score"][grid.best_index_]),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "sparsity": coefficient_sparsity(best_estimator),
    }
    return {
        "grid_rows": grid_rows,
        "best_row": best_row,
        "best_estimator": best_estimator,
        "confusion_matrix": cm,
        "classification_report": report,
    }
