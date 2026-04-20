"""Plot helpers for experiment 3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_grouped_accuracy(rows: list[dict], title: str, output_path: str | Path) -> None:
    output_path = _ensure_parent(output_path)
    names = [row["name"] for row in rows]
    cv_mean = np.asarray([row["cv_mean"] for row in rows], dtype=float)
    cv_std = np.asarray([row["cv_std"] for row in rows], dtype=float)
    test_acc = np.asarray([row["test_accuracy"] for row in rows], dtype=float)

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.bar(x - width / 2, cv_mean, width=width, label="CV mean", color="#4C78A8", yerr=cv_std, capsize=4)
    ax.bar(x + width / 2, test_acc, width=width, label="Test accuracy", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def plot_tuning_curve(rows: list[dict], title: str, output_path: str | Path) -> None:
    output_path = _ensure_parent(output_path)
    c_values = np.asarray([row["C"] for row in rows], dtype=float)
    cv_mean = np.asarray([row["cv_mean"] for row in rows], dtype=float)
    cv_std = np.asarray([row["cv_std"] for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(c_values, cv_mean, marker="o", color="#4C78A8")
    ax.fill_between(c_values, cv_mean - cv_std, cv_mean + cv_std, alpha=0.2, color="#4C78A8")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("Cross-validation accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def plot_noise_comparison(
    clean_rows: list[dict],
    noisy_rows: list[dict],
    title: str,
    output_path: str | Path,
) -> None:
    output_path = _ensure_parent(output_path)
    names = [row["name"] for row in clean_rows]
    clean_acc = np.asarray([row["test_accuracy"] for row in clean_rows], dtype=float)
    noisy_acc = np.asarray([row["test_accuracy"] for row in noisy_rows], dtype=float)

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.bar(x - width / 2, clean_acc, width=width, label="Clean test", color="#54A24B")
    ax.bar(x + width / 2, noisy_acc, width=width, label="Noisy test", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: list[str],
    title: str,
    output_path: str | Path,
) -> None:
    output_path = _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(label_names)))
    ax.set_yticks(np.arange(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for row_idx in range(cm.shape[0]):
        for col_idx in range(cm.shape[1]):
            value = int(cm[row_idx, col_idx])
            ax.text(
                col_idx,
                row_idx,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def plot_image_preview(
    clean_rgb: np.ndarray,
    noisy_rgb: np.ndarray,
    title: str,
    output_path: str | Path,
) -> None:
    output_path = _ensure_parent(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
    axes[0].imshow(clean_rgb)
    axes[0].set_title("Clean")
    axes[0].axis("off")

    axes[1].imshow(noisy_rgb)
    axes[1].set_title("Noisy")
    axes[1].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()
