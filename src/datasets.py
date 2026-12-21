"""Dataset loading and stratified splitting utilities for UCI tabular benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo

BANKNOTE_UCI_ID: Final[int] = 267
IRIS_UCI_ID: Final[int] = 53

DATASET_REGISTRY: Final[dict[str, tuple[str, int]]] = {
    "banknote": ("banknote", BANKNOTE_UCI_ID),
    "banknote_authentication": ("banknote", BANKNOTE_UCI_ID),
    "iris": ("iris", IRIS_UCI_ID),
}


@dataclass(frozen=True)
class TabularDataset:
    """Raw numerical tabular dataset loaded from the UCI ML Repository."""

    name: str
    uci_id: int
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class DatasetSplit:
    """Stratified train/test (and optional validation) split of a tabular dataset."""

    name: str
    uci_id: int
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    X_val: np.ndarray | None = None
    y_val: np.ndarray | None = None


def _resolve_dataset(name: str) -> tuple[str, int]:
    """Resolve a dataset name or alias to its canonical name and UCI ID."""
    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized not in DATASET_REGISTRY:
        supported = sorted({canonical for canonical, _ in DATASET_REGISTRY.values()})
        raise ValueError(
            f"Unsupported dataset {name!r}. Supported datasets: {', '.join(supported)}."
        )
    return DATASET_REGISTRY[normalized]


def _extract_features_and_targets(
    features_df: pd.DataFrame | None,
    targets_df: pd.DataFrame | None,
    dataset_name: str,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Validate and convert UCI feature/target DataFrames to NumPy arrays."""
    if features_df is None or features_df.empty:
        raise ValueError(f"Dataset {dataset_name!r} has no feature columns.")
    if targets_df is None or targets_df.empty:
        raise ValueError(f"Dataset {dataset_name!r} has no target column.")
    if targets_df.shape[1] != 1:
        raise ValueError(
            f"Dataset {dataset_name!r} expected a single target column, "
            f"got {targets_df.shape[1]}."
        )

    X = features_df.to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Dataset {dataset_name!r} contains NaN or infinite feature values.")

    raw_targets = targets_df.iloc[:, 0]
    if raw_targets.isna().any():
        raise ValueError(f"Dataset {dataset_name!r} contains missing target values.")

    label_encoder = LabelEncoder()
    y = np.asarray(label_encoder.fit_transform(raw_targets.to_numpy()), dtype=np.int64)

    feature_names = tuple(str(col) for col in features_df.columns)
    class_names = tuple(str(cls) for cls in label_encoder.classes_)
    return X, y, feature_names, class_names


def load_uci_dataset(name: str) -> TabularDataset:
    """Load a supported tabular dataset from the UCI ML Repository via ``ucimlrepo``.

    Args:
        name: Dataset identifier (``"banknote"`` / ``"banknote_authentication"`` or
            ``"iris"``).

    Returns:
        A ``TabularDataset`` with float64 features and integer-encoded class labels.
    """
    canonical_name, uci_id = _resolve_dataset(name)
    raw_dataset = fetch_ucirepo(id=uci_id)
    X, y, feature_names, class_names = _extract_features_and_targets(
        features_df=raw_dataset.data.features,
        targets_df=raw_dataset.data.targets,
        dataset_name=canonical_name,
    )
    return TabularDataset(
        name=canonical_name,
        uci_id=uci_id,
        X=X,
        y=y,
        feature_names=feature_names,
        class_names=class_names,
    )


def load_banknote_authentication() -> TabularDataset:
    """Load the UCI Banknote Authentication dataset (id=267)."""
    return load_uci_dataset("banknote")


def load_iris() -> TabularDataset:
    """Load the UCI Iris dataset (id=53)."""
    return load_uci_dataset("iris")


def _validate_random_seed(random_seed: int) -> int:
    """Validate that ``random_seed`` is a non-boolean integer."""
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError(
            f"random_seed must be an integer, got {type(random_seed).__name__}."
        )
    return random_seed


def stratified_split(
    dataset: TabularDataset,
    test_size: float = 0.2,
    val_size: float = 0.0,
    random_seed: int = 42,
) -> DatasetSplit:
    """Create a reproducible stratified train/test (or train/val/test) split.

    No preprocessing or discretization is performed here so callers can fit
    encoders strictly on ``X_train`` without data leakage.

    Args:
        dataset: Loaded ``TabularDataset`` to split.
        test_size: Fraction of samples reserved for the test split, in ``(0, 1)``.
        val_size: Optional fraction of total samples reserved for validation,
            in ``[0, 1)`` with ``test_size + val_size < 1``.
        random_seed: Explicit random seed controlling the stratified split.

    Returns:
        A ``DatasetSplit`` containing the stratified arrays.
    """
    if isinstance(test_size, bool) or not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}.")
    if isinstance(val_size, bool) or not (0.0 <= val_size < 1.0):
        raise ValueError(f"val_size must be in [0, 1), got {val_size}.")
    if test_size + val_size >= 1.0:
        raise ValueError(
            f"test_size + val_size must be strictly less than 1.0, "
            f"got {test_size + val_size}."
        )
    _validate_random_seed(random_seed)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        stratify=dataset.y,
        random_state=random_seed,
    )

    X_val: np.ndarray | None = None
    y_val: np.ndarray | None = None

    if val_size > 0.0:
        relative_val_size = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=relative_val_size,
            stratify=y_train_full,
            random_state=random_seed,
        )
    else:
        X_train, y_train = X_train_full, y_train_full

    return DatasetSplit(
        name=dataset.name,
        uci_id=dataset.uci_id,
        X_train=np.asarray(X_train, dtype=np.float64),
        X_test=np.asarray(X_test, dtype=np.float64),
        y_train=np.asarray(y_train, dtype=np.int64),
        y_test=np.asarray(y_test, dtype=np.int64),
        feature_names=dataset.feature_names,
        class_names=dataset.class_names,
        X_val=None if X_val is None else np.asarray(X_val, dtype=np.float64),
        y_val=None if y_val is None else np.asarray(y_val, dtype=np.int64),
    )


def stratified_kfold_splits(
    dataset: TabularDataset,
    n_splits: int = 5,
    random_seed: int = 42,
) -> list[DatasetSplit]:
    """Create reproducible stratified K-Fold train/test splits.

    No preprocessing or discretization is performed here so callers can fit
    encoders strictly on ``fold.X_train`` inside each fold without data leakage.

    Args:
        dataset: Loaded ``TabularDataset`` to partition.
        n_splits: Number of folds, an integer ``>= 2``.
        random_seed: Explicit random seed controlling fold shuffling.

    Returns:
        List of ``n_splits`` ``DatasetSplit`` instances (with ``X_val=None`` and
        ``y_val=None``) whose test sets form a disjoint cover of ``dataset``.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
    _validate_random_seed(random_seed)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )

    folds: list[DatasetSplit] = []
    for train_idx, test_idx in splitter.split(dataset.X, dataset.y):
        folds.append(
            DatasetSplit(
                name=dataset.name,
                uci_id=dataset.uci_id,
                X_train=np.asarray(dataset.X[train_idx], dtype=np.float64),
                X_test=np.asarray(dataset.X[test_idx], dtype=np.float64),
                y_train=np.asarray(dataset.y[train_idx], dtype=np.int64),
                y_test=np.asarray(dataset.y[test_idx], dtype=np.int64),
                feature_names=dataset.feature_names,
                class_names=dataset.class_names,
                X_val=None,
                y_val=None,
            )
        )
    return folds


def load_dataset_split(
    name: str,
    test_size: float = 0.2,
    val_size: float = 0.0,
    random_seed: int = 42,
) -> DatasetSplit:
    """Load a supported UCI dataset and return its stratified split.

    Args:
        name: Dataset identifier (``"banknote"`` or ``"iris"``).
        test_size: Fraction of samples in the test set.
        val_size: Optional fraction of total samples in the validation set.
        random_seed: Explicit random seed for reproducible stratified splitting.

    Returns:
        A ``DatasetSplit`` ready for leakage-free training and evaluation.
    """
    dataset = load_uci_dataset(name)
    return stratified_split(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_seed=random_seed,
    )
