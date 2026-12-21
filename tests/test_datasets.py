"""Unit tests for UCI dataset loading and stratified splitting in ``src/datasets.py``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.datasets import (
    BANKNOTE_UCI_ID,
    IRIS_UCI_ID,
    TabularDataset,
    load_banknote_authentication,
    load_dataset_split,
    load_iris,
    load_uci_dataset,
    stratified_kfold_splits,
    stratified_split,
)


def _make_mock_uci_response(
    n_samples: int,
    n_features: int,
    labels: list[object],
) -> SimpleNamespace:
    rng = np.random.default_rng(0)
    features_df = pd.DataFrame(
        rng.normal(size=(n_samples, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    targets_df = pd.DataFrame({"class": labels})
    return SimpleNamespace(data=SimpleNamespace(features=features_df, targets=targets_df))


class TestUCIDatasetLoading:
    """Verify UCI dataset ID resolution and DataFrame-to-NumPy extraction."""

    def test_load_banknote_uses_uci_id_267(self) -> None:
        mock_resp = _make_mock_uci_response(
            n_samples=40,
            n_features=4,
            labels=[0] * 22 + [1] * 18,
        )
        with patch("src.datasets.fetch_ucirepo", return_value=mock_resp) as mock_fetch:
            ds = load_banknote_authentication()

        mock_fetch.assert_called_once_with(id=BANKNOTE_UCI_ID)
        assert ds.name == "banknote"
        assert ds.uci_id == 267
        assert ds.X.shape == (40, 4)
        assert ds.X.dtype == np.float64
        assert ds.y.dtype == np.int64
        assert ds.class_names == ("0", "1")

    def test_load_iris_uses_uci_id_53_and_encodes_string_labels(self) -> None:
        labels = ["Iris-setosa"] * 20 + ["Iris-versicolor"] * 20 + ["Iris-virginica"] * 20
        mock_resp = _make_mock_uci_response(n_samples=60, n_features=4, labels=labels)
        with patch("src.datasets.fetch_ucirepo", return_value=mock_resp) as mock_fetch:
            ds = load_iris()

        mock_fetch.assert_called_once_with(id=IRIS_UCI_ID)
        assert ds.name == "iris"
        assert ds.uci_id == 53
        assert ds.X.shape == (60, 4)
        assert set(ds.y.tolist()) == {0, 1, 2}
        assert ds.class_names == ("Iris-setosa", "Iris-versicolor", "Iris-virginica")

    def test_unknown_dataset_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported dataset"):
            load_uci_dataset("nonexistent_dataset")


class TestStratifiedSplit:
    """Verify stratified train/test and train/val/test splitting and determinism."""

    @staticmethod
    def _synthetic_dataset() -> TabularDataset:
        rng = np.random.default_rng(123)
        X = rng.normal(size=(150, 4))
        y = np.array([0] * 50 + [1] * 50 + [2] * 50, dtype=np.int64)
        return TabularDataset(
            name="iris",
            uci_id=53,
            X=X,
            y=y,
            feature_names=("f0", "f1", "f2", "f3"),
            class_names=("c0", "c1", "c2"),
        )

    def test_stratified_train_test_preserves_class_proportions(self) -> None:
        ds = self._synthetic_dataset()
        split = stratified_split(ds, test_size=0.2, random_seed=42)

        assert split.X_train.shape == (120, 4)
        assert split.X_test.shape == (30, 4)
        assert split.X_val is None
        assert split.y_val is None

        assert np.bincount(split.y_train).tolist() == [40, 40, 40]
        assert np.bincount(split.y_test).tolist() == [10, 10, 10]

    def test_stratified_train_val_test_preserves_class_proportions(self) -> None:
        ds = self._synthetic_dataset()
        split = stratified_split(ds, test_size=0.2, val_size=0.2, random_seed=42)

        assert split.X_val is not None
        assert split.y_val is not None
        assert split.X_train.shape == (90, 4)
        assert split.X_val.shape == (30, 4)
        assert split.X_test.shape == (30, 4)

        assert np.bincount(split.y_train).tolist() == [30, 30, 30]
        assert np.bincount(split.y_val).tolist() == [10, 10, 10]
        assert np.bincount(split.y_test).tolist() == [10, 10, 10]

    def test_random_seed_reproducibility(self) -> None:
        ds = self._synthetic_dataset()
        split_a = stratified_split(ds, test_size=0.2, random_seed=42)
        split_b = stratified_split(ds, test_size=0.2, random_seed=42)
        split_c = stratified_split(ds, test_size=0.2, random_seed=99)

        np.testing.assert_array_equal(split_a.X_train, split_b.X_train)
        np.testing.assert_array_equal(split_a.X_test, split_b.X_test)
        np.testing.assert_array_equal(split_a.y_train, split_b.y_train)
        np.testing.assert_array_equal(split_a.y_test, split_b.y_test)
        assert not np.array_equal(split_a.X_test, split_c.X_test)

    def test_load_dataset_split_convenience(self) -> None:
        mock_resp = _make_mock_uci_response(
            n_samples=100,
            n_features=4,
            labels=[0] * 60 + [1] * 40,
        )
        with patch("src.datasets.fetch_ucirepo", return_value=mock_resp):
            split = load_dataset_split("banknote", test_size=0.2, random_seed=42)

        assert split.X_train.shape == (80, 4)
        assert split.X_test.shape == (20, 4)
        assert np.bincount(split.y_test).tolist() == [12, 8]

    @staticmethod
    def _synthetic_dataset_with_ids(n_per_class: int = 50) -> TabularDataset:
        """Dataset where column 0 stores a unique integer sample ID."""
        rng = np.random.default_rng(123)
        n_total = 3 * n_per_class
        ids = np.arange(n_total, dtype=np.float64).reshape(-1, 1)
        features = rng.normal(size=(n_total, 3))
        X = np.hstack([ids, features])
        y = np.array(
            [0] * n_per_class + [1] * n_per_class + [2] * n_per_class,
            dtype=np.int64,
        )
        return TabularDataset(
            name="iris",
            uci_id=53,
            X=X,
            y=y,
            feature_names=("id", "f1", "f2", "f3"),
            class_names=("c0", "c1", "c2"),
        )

    def test_stratified_split_has_zero_overlap_and_full_coverage(self) -> None:
        ds = self._synthetic_dataset_with_ids()
        all_ids = set(ds.X[:, 0].tolist())

        # Train / test split
        split = stratified_split(ds, test_size=0.2, random_seed=42)
        train_ids = set(split.X_train[:, 0].tolist())
        test_ids = set(split.X_test[:, 0].tolist())
        assert train_ids.isdisjoint(test_ids)
        assert train_ids | test_ids == all_ids
        assert len(train_ids) == split.X_train.shape[0]
        assert len(test_ids) == split.X_test.shape[0]

        # Train / val / test split
        split_val = stratified_split(ds, test_size=0.2, val_size=0.2, random_seed=42)
        assert split_val.X_val is not None
        train_ids_v = set(split_val.X_train[:, 0].tolist())
        val_ids_v = set(split_val.X_val[:, 0].tolist())
        test_ids_v = set(split_val.X_test[:, 0].tolist())
        assert train_ids_v.isdisjoint(val_ids_v)
        assert train_ids_v.isdisjoint(test_ids_v)
        assert val_ids_v.isdisjoint(test_ids_v)
        assert train_ids_v | val_ids_v | test_ids_v == all_ids

    @pytest.mark.parametrize(
        ("test_size", "val_size"),
        [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.5),
            (0.2, -0.1),
            (True, 0.0),
            (0.2, False),
        ],
    )
    def test_invalid_split_sizes_raise(self, test_size: float, val_size: float) -> None:
        ds = self._synthetic_dataset()
        with pytest.raises(ValueError):
            stratified_split(ds, test_size=test_size, val_size=val_size)

    def test_invalid_random_seed_raises(self) -> None:
        ds = self._synthetic_dataset()
        with pytest.raises(TypeError):
            stratified_split(ds, random_seed=True)  # type: ignore[arg-type]


class TestStratifiedKFoldSplits:
    """Verify stratified K-Fold partitioning, non-overlap, and determinism."""

    @staticmethod
    def _synthetic_dataset_with_ids() -> TabularDataset:
        rng = np.random.default_rng(7)
        ids = np.arange(150, dtype=np.float64).reshape(-1, 1)
        features = rng.normal(size=(150, 3))
        X = np.hstack([ids, features])
        y = np.array([0] * 50 + [1] * 50 + [2] * 50, dtype=np.int64)
        return TabularDataset(
            name="iris",
            uci_id=53,
            X=X,
            y=y,
            feature_names=("id", "f1", "f2", "f3"),
            class_names=("c0", "c1", "c2"),
        )

    def test_kfold_disjoint_full_coverage_and_stratification(self) -> None:
        ds = self._synthetic_dataset_with_ids()
        all_ids = set(ds.X[:, 0].tolist())
        folds = stratified_kfold_splits(ds, n_splits=5, random_seed=42)

        assert len(folds) == 5
        seen_test_ids: set[float] = set()

        for fold in folds:
            assert fold.name == ds.name
            assert fold.uci_id == ds.uci_id
            assert fold.X_val is None
            assert fold.y_val is None
            assert fold.X_train.dtype == np.float64
            assert fold.X_test.dtype == np.float64
            assert fold.y_train.dtype == np.int64
            assert fold.y_test.dtype == np.int64
            assert fold.X_train.shape == (120, 4)
            assert fold.X_test.shape == (30, 4)

            # Exact stratification per fold
            assert np.bincount(fold.y_train).tolist() == [40, 40, 40]
            assert np.bincount(fold.y_test).tolist() == [10, 10, 10]

            # Zero overlap between train and test inside each fold
            train_ids = set(fold.X_train[:, 0].tolist())
            test_ids = set(fold.X_test[:, 0].tolist())
            assert train_ids.isdisjoint(test_ids)
            assert train_ids | test_ids == all_ids

            # Pairwise disjoint test folds across K folds
            assert seen_test_ids.isdisjoint(test_ids)
            seen_test_ids.update(test_ids)

        assert seen_test_ids == all_ids

    def test_kfold_random_seed_reproducibility(self) -> None:
        ds = self._synthetic_dataset_with_ids()
        folds_a = stratified_kfold_splits(ds, n_splits=5, random_seed=42)
        folds_b = stratified_kfold_splits(ds, n_splits=5, random_seed=42)
        folds_c = stratified_kfold_splits(ds, n_splits=5, random_seed=99)

        for fa, fb in zip(folds_a, folds_b, strict=True):
            np.testing.assert_array_equal(fa.X_train, fb.X_train)
            np.testing.assert_array_equal(fa.X_test, fb.X_test)
            np.testing.assert_array_equal(fa.y_train, fb.y_train)
            np.testing.assert_array_equal(fa.y_test, fb.y_test)

        assert any(
            not np.array_equal(fa.X_test, fc.X_test)
            for fa, fc in zip(folds_a, folds_c, strict=True)
        )

    @pytest.mark.parametrize("bad_splits", [0, 1, -3, True, 2.5])
    def test_kfold_invalid_n_splits_raises(self, bad_splits: object) -> None:
        ds = self._synthetic_dataset_with_ids()
        with pytest.raises(ValueError):
            stratified_kfold_splits(ds, n_splits=bad_splits)  # type: ignore[arg-type]

    def test_kfold_invalid_random_seed_raises(self) -> None:
        ds = self._synthetic_dataset_with_ids()
        with pytest.raises(TypeError):
            stratified_kfold_splits(ds, n_splits=5, random_seed=False)  # type: ignore[arg-type]
