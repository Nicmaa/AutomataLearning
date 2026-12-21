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

    @pytest.mark.parametrize(
        ("test_size", "val_size"),
        [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.5),
            (0.2, -0.1),
        ],
    )
    def test_invalid_split_sizes_raise(self, test_size: float, val_size: float) -> None:
        ds = self._synthetic_dataset()
        with pytest.raises(ValueError):
            stratified_split(ds, test_size=test_size, val_size=val_size)
