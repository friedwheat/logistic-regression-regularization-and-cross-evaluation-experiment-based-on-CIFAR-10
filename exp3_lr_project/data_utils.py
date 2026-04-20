"""Data loading and feature preparation for experiment 3.

This module is adapted from the experiment 2 project layout, especially the
loader, subset sampling, and image-to-feature conversion logic used in
`cifar10_subset_viewer.py`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


IMAGE_SIDE = 32
NUM_CHANNELS = 3
DEFAULT_FEATURE_NAME = "gray_24x24"
DEFAULT_LABEL_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

GRAY_FEATURE_SPECS = {
    "gray_4x4": (4, 4),
    "gray_8x8": (8, 8),
    "gray_12x12": (12, 12),
    "gray_16x16": (16, 16),
    "gray_24x24": (24, 24),
    "gray_32x32": (32, 32),
}
COLOR_FEATURE_NAME = "color_32x32x3"
ALL_FEATURE_NAMES = tuple(GRAY_FEATURE_SPECS.keys()) + (COLOR_FEATURE_NAME,)


@dataclass
class DatasetBundle:
    feature_name: str
    feature_dim: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_rgb: np.ndarray
    test_rgb: np.ndarray
    label_names: list[str]


def detect_cifar_format(data_dir: str | Path) -> str:
    data_dir = Path(data_dir)
    if (data_dir / "data_batch_1").is_file():
        return "pickle"
    if (data_dir / "data_batch_1.bin").is_file():
        return "binary"
    raise FileNotFoundError(
        "Cannot find CIFAR-10 files in data_dir. Expected data_batch_1 or data_batch_1.bin."
    )


def load_cifar10_pickle(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 from python pickled batch files."""

    data_dir = Path(data_dir)

    def _read_pickle(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with path.open("rb") as handle:
            data = pickle.load(handle, encoding="bytes")
        x = data.get(b"data", data.get("data"))
        y = data.get(b"labels", data.get("labels"))
        if x is None or y is None:
            raise ValueError(f"Invalid CIFAR pickle file: {path}")
        return np.asarray(x, dtype=np.uint8), np.asarray(y, dtype=np.int64)

    train_x, train_y = [], []
    for batch_id in range(1, 6):
        batch_x, batch_y = _read_pickle(data_dir / f"data_batch_{batch_id}")
        train_x.append(batch_x)
        train_y.append(batch_y)

    x_test, y_test = _read_pickle(data_dir / "test_batch")
    x_train = np.concatenate(train_x, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    return x_train, y_train, x_test, y_test


def load_cifar10_binary(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 from binary batch files (.bin)."""

    data_dir = Path(data_dir)

    def _read_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size % 3073 != 0:
            raise ValueError(f"Unexpected CIFAR binary file size: {path}")
        records = raw.reshape(-1, 3073)
        y = records[:, 0].astype(np.int64)
        x = records[:, 1:]
        return x, y

    train_x, train_y = [], []
    for batch_id in range(1, 6):
        batch_x, batch_y = _read_bin(data_dir / f"data_batch_{batch_id}.bin")
        train_x.append(batch_x)
        train_y.append(batch_y)

    x_test, y_test = _read_bin(data_dir / "test_batch.bin")
    x_train = np.concatenate(train_x, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    return x_train, y_train, x_test, y_test


def load_cifar10_dataset(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_format = detect_cifar_format(data_dir)
    if data_format == "pickle":
        return load_cifar10_pickle(data_dir)
    return load_cifar10_binary(data_dir)


def load_label_names(data_dir: str | Path) -> list[str]:
    data_dir = Path(data_dir)
    meta_pickle = data_dir / "batches.meta"
    meta_txt = data_dir / "batches.meta.txt"

    if meta_pickle.is_file():
        with meta_pickle.open("rb") as handle:
            meta = pickle.load(handle, encoding="bytes")
        names = meta.get(b"label_names", meta.get("label_names"))
        if names is not None:
            return [name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in names]

    if meta_txt.is_file():
        with meta_txt.open("r", encoding="utf-8") as handle:
            names = [line.strip() for line in handle if line.strip()]
        if len(names) == 10:
            return names

    return DEFAULT_LABEL_NAMES.copy()


def vector_to_rgb_image(flattened: np.ndarray) -> np.ndarray:
    return flattened.reshape(NUM_CHANNELS, IMAGE_SIDE, IMAGE_SIDE).transpose(1, 2, 0).astype(np.uint8)


def vectors_to_rgb_images(vectors: np.ndarray) -> np.ndarray:
    return np.stack([vector_to_rgb_image(vector) for vector in vectors], axis=0)


def stratified_pick(
    x: np.ndarray,
    y: np.ndarray,
    per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    selected = []
    for cls in range(10):
        cls_idx = np.where(y == cls)[0]
        if cls_idx.size < per_class:
            raise ValueError(
                f"Class {cls} has only {cls_idx.size} samples, fewer than requested {per_class}."
            )
        chosen = rng.choice(cls_idx, size=per_class, replace=False)
        selected.append(chosen)

    selected_idx = np.concatenate(selected)
    rng.shuffle(selected_idx)
    return x[selected_idx], y[selected_idx]


def build_subset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    train_per_class: int = 200,
    test_per_class: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train_sub, y_train_sub = stratified_pick(x_train, y_train, train_per_class, rng)
    x_test_sub, y_test_sub = stratified_pick(x_test, y_test, test_per_class, rng)
    return x_train_sub, y_train_sub, x_test_sub, y_test_sub


def get_feature_dim(feature_name: str) -> int:
    if feature_name == COLOR_FEATURE_NAME:
        return IMAGE_SIDE * IMAGE_SIDE * NUM_CHANNELS
    if feature_name not in GRAY_FEATURE_SPECS:
        raise KeyError(f"Unknown feature name: {feature_name}")
    height, width = GRAY_FEATURE_SPECS[feature_name]
    return height * width


def _rgb_to_gray_feature(image_rgb: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    height, width = out_hw
    pil_image = Image.fromarray(image_rgb, mode="RGB").convert("L")
    resized = pil_image.resize((width, height), resample=Image.Resampling.BOX)
    feature = np.asarray(resized, dtype=np.float32).reshape(-1) / 255.0
    return feature


def build_feature_matrix(images_rgb: np.ndarray, feature_name: str) -> np.ndarray:
    if feature_name == COLOR_FEATURE_NAME:
        return images_rgb.reshape(images_rgb.shape[0], -1).astype(np.float32) / 255.0

    if feature_name not in GRAY_FEATURE_SPECS:
        raise KeyError(f"Unknown feature name: {feature_name}")

    out_hw = GRAY_FEATURE_SPECS[feature_name]
    features = np.empty((images_rgb.shape[0], get_feature_dim(feature_name)), dtype=np.float32)
    for idx, image_rgb in enumerate(images_rgb):
        features[idx] = _rgb_to_gray_feature(image_rgb, out_hw)
    return features


def _cache_has_required_keys(
    cache_path: Path,
    feature_names: Iterable[str],
    train_per_class: int,
    test_per_class: int,
) -> bool:
    if not cache_path.is_file():
        return False

    try:
        with np.load(cache_path) as data:
            expected_train = train_per_class * 10
            expected_test = test_per_class * 10
            if data["y_train"].shape[0] != expected_train or data["y_test"].shape[0] != expected_test:
                return False

            required = {"train_rgb", "test_rgb", "y_train", "y_test", "label_names"}
            for name in feature_names:
                required.add(f"X_train_{name}")
                required.add(f"X_test_{name}")
            return required.issubset(set(data.files))
    except Exception:
        return False


def build_feature_cache(
    data_dir: str | Path,
    cache_path: str | Path,
    train_per_class: int = 200,
    test_per_class: int = 50,
    seed: int = 42,
    feature_names: Iterable[str] = ALL_FEATURE_NAMES,
) -> Path:
    data_dir = Path(data_dir)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test = load_cifar10_dataset(data_dir)
    x_train_sub, y_train_sub, x_test_sub, y_test_sub = build_subset(
        x_train,
        y_train,
        x_test,
        y_test,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
        seed=seed,
    )

    train_rgb = vectors_to_rgb_images(x_train_sub)
    test_rgb = vectors_to_rgb_images(x_test_sub)
    label_names = load_label_names(data_dir)

    save_dict: dict[str, np.ndarray] = {
        "y_train": y_train_sub,
        "y_test": y_test_sub,
        "train_rgb": train_rgb,
        "test_rgb": test_rgb,
        "label_names": np.asarray(label_names),
    }

    for feature_name in feature_names:
        save_dict[f"X_train_{feature_name}"] = build_feature_matrix(train_rgb, feature_name)
        save_dict[f"X_test_{feature_name}"] = build_feature_matrix(test_rgb, feature_name)

    np.savez_compressed(cache_path, **save_dict)
    return cache_path


def prepare_dataset(
    data_dir: str | Path,
    cache_path: str | Path,
    feature_name: str = DEFAULT_FEATURE_NAME,
    train_per_class: int = 200,
    test_per_class: int = 50,
    seed: int = 42,
    rebuild_cache: bool = False,
) -> DatasetBundle:
    cache_path = Path(cache_path)
    if feature_name not in ALL_FEATURE_NAMES:
        raise KeyError(f"Unsupported feature name: {feature_name}")

    if rebuild_cache or not _cache_has_required_keys(
        cache_path=cache_path,
        feature_names=ALL_FEATURE_NAMES,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
    ):
        build_feature_cache(
            data_dir=data_dir,
            cache_path=cache_path,
            train_per_class=train_per_class,
            test_per_class=test_per_class,
            seed=seed,
            feature_names=ALL_FEATURE_NAMES,
        )

    with np.load(cache_path) as data:
        label_names = [str(name) for name in data["label_names"].tolist()]
        return DatasetBundle(
            feature_name=feature_name,
            feature_dim=get_feature_dim(feature_name),
            X_train=np.asarray(data[f"X_train_{feature_name}"], dtype=np.float32),
            y_train=np.asarray(data["y_train"], dtype=np.int64),
            X_test=np.asarray(data[f"X_test_{feature_name}"], dtype=np.float32),
            y_test=np.asarray(data["y_test"], dtype=np.int64),
            train_rgb=np.asarray(data["train_rgb"], dtype=np.uint8),
            test_rgb=np.asarray(data["test_rgb"], dtype=np.uint8),
            label_names=label_names,
        )


def apply_image_noise(
    images_rgb: np.ndarray,
    noise_type: str,
    noise_level: float,
    seed: int = 42,
) -> np.ndarray:
    if noise_level <= 0 or noise_type == "none":
        return images_rgb.copy()

    rng = np.random.default_rng(seed)
    noisy = images_rgb.astype(np.float32) / 255.0

    if noise_type == "gaussian":
        noisy += rng.normal(loc=0.0, scale=noise_level, size=noisy.shape)
    elif noise_type == "uniform":
        noisy += rng.uniform(low=-noise_level, high=noise_level, size=noisy.shape)
    elif noise_type == "salt_pepper":
        mask = rng.random(size=noisy.shape[:3])
        salt = mask < (noise_level / 2.0)
        pepper = (mask >= (noise_level / 2.0)) & (mask < noise_level)
        noisy[salt] = 1.0
        noisy[pepper] = 0.0
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    noisy = np.clip(noisy, 0.0, 1.0)
    return (noisy * 255.0).round().astype(np.uint8)


def make_noisy_feature_bundle(
    bundle: DatasetBundle,
    noise_type: str,
    noise_level: float,
    seed: int = 42,
) -> DatasetBundle:
    noisy_train_rgb = apply_image_noise(bundle.train_rgb, noise_type=noise_type, noise_level=noise_level, seed=seed)
    noisy_test_rgb = apply_image_noise(bundle.test_rgb, noise_type=noise_type, noise_level=noise_level, seed=seed + 1)

    return DatasetBundle(
        feature_name=bundle.feature_name,
        feature_dim=bundle.feature_dim,
        X_train=build_feature_matrix(noisy_train_rgb, bundle.feature_name),
        y_train=bundle.y_train.copy(),
        X_test=build_feature_matrix(noisy_test_rgb, bundle.feature_name),
        y_test=bundle.y_test.copy(),
        train_rgb=noisy_train_rgb,
        test_rgb=noisy_test_rgb,
        label_names=bundle.label_names.copy(),
    )
