"""Unit tests for discretization and string encoders in ``src/encoders.py``."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from src.encoders import (
    BaseEncoder,
    BinaryEncoder,
    GrayCodeEncoder,
    SymbolicEncoder,
    create_encoder,
)


def hamming_distance(a: str, b: str) -> int:
    """Return the Hamming distance between two equal-length strings."""
    assert len(a) == len(b)
    return sum(ch_a != ch_b for ch_a, ch_b in zip(a, b, strict=True))


class TestGrayCodeEncoder:
    """Verify Gray code mathematical properties and end-to-end encoding."""

    @pytest.mark.parametrize("n_bins", [2, 3, 4, 5, 7, 8, 12, 16, 32])
    def test_adjacent_bins_differ_by_exactly_one_bit(self, n_bins: int) -> None:
        encoder = GrayCodeEncoder(n_bins=n_bins)
        codes = [encoder.encode_bin(i) for i in range(n_bins)]

        # All codes must be unique and have identical fixed bit width
        assert len(set(codes)) == n_bins
        assert all(len(code) == encoder.bit_width for code in codes)
        assert all(set(code) <= {"0", "1"} for code in codes)

        for i in range(n_bins - 1):
            assert hamming_distance(codes[i], codes[i + 1]) == 1, (
                f"Expected Hamming distance 1 between bin {i} ({codes[i]}) "
                f"and bin {i + 1} ({codes[i + 1]}) for n_bins={n_bins}."
            )

    @pytest.mark.parametrize("n_bins", [2, 4, 8, 16])
    def test_cyclic_wraparound_for_powers_of_two(self, n_bins: int) -> None:
        encoder = GrayCodeEncoder(n_bins=n_bins)
        first = encoder.encode_bin(0)
        last = encoder.encode_bin(n_bins - 1)
        assert hamming_distance(first, last) == 1

    def test_known_gray_code_values(self) -> None:
        enc4 = GrayCodeEncoder(n_bins=4)
        assert [enc4.encode_bin(i) for i in range(4)] == ["00", "01", "11", "10"]

        enc8 = GrayCodeEncoder(n_bins=8)
        assert [enc8.encode_bin(i) for i in range(8)] == [
            "000",
            "001",
            "011",
            "010",
            "110",
            "111",
            "101",
            "100",
        ]

    def test_end_to_end_adjacent_bins_single_feature(self) -> None:
        # Uniform edges on [0, 8] with 8 bins -> [0,1), [1,2), ..., [7,8]
        X_train = np.linspace(0.0, 8.0, 81).reshape(-1, 1)
        encoder = GrayCodeEncoder(n_bins=8, strategy="uniform", random_seed=42)
        encoder.fit(X_train)

        bin_centers = np.array([[i + 0.5] for i in range(8)])
        encoded = encoder.transform(bin_centers)
        assert encoded == ["000", "001", "011", "010", "110", "111", "101", "100"]
        for i in range(len(encoded) - 1):
            assert hamming_distance(encoded[i], encoded[i + 1]) == 1


class TestBinaryEncoder:
    """Verify standard binary encoding outputs and structure."""

    def test_known_binary_values(self) -> None:
        enc4 = BinaryEncoder(n_bins=4)
        assert enc4.bit_width == 2
        assert enc4.alphabet == ("0", "1")
        assert [enc4.encode_bin(i) for i in range(4)] == ["00", "01", "10", "11"]

        enc5 = BinaryEncoder(n_bins=5)
        assert enc5.bit_width == 3
        assert [enc5.encode_bin(i) for i in range(5)] == [
            "000",
            "001",
            "010",
            "011",
            "100",
        ]

    def test_multi_feature_concatenation(self) -> None:
        X_train = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [2.0, 2.0],
                [4.0, 4.0],
            ]
        )
        encoder = BinaryEncoder(n_bins=4, strategy="uniform")
        encoder.fit(X_train)

        X_probe = np.array([[0.5, 3.5], [2.5, 1.5]])
        # Feature bins: [0, 3] -> "00" + "11" = "0011"; [2, 1] -> "10" + "01" = "1001"
        assert encoder.transform(X_probe) == ["0011", "1001"]
        assert encoder.transform_sequences(X_probe) == [
            ("0", "0", "1", "1"),
            ("1", "0", "0", "1"),
        ]


class TestSymbolicEncoder:
    """Verify symbolic encoding alphabet, lengths, and custom symbols."""

    def test_default_symbolic_encoding(self) -> None:
        X_train = np.array([[0.0, 0.0], [4.0, 4.0]])
        encoder = SymbolicEncoder(n_bins=4, strategy="uniform")
        encoder.fit(X_train)

        assert encoder.alphabet == ("A", "B", "C", "D")
        assert encoder.symbols_per_feature == 1

        X_probe = np.array([[0.5, 3.5], [1.5, 2.5]])
        assert encoder.transform(X_probe) == ["AD", "BC"]

    def test_custom_symbols(self) -> None:
        encoder = SymbolicEncoder(n_bins=3, symbols=("x", "y", "z"))
        assert [encoder.encode_bin(i) for i in range(3)] == ["x", "y", "z"]

    @pytest.mark.parametrize(
        "bad_symbols",
        [
            ["A", "B"],  # fewer than n_bins=3
            ["A", "A", "B"],  # duplicate symbols
            ["AB", "C", "D"],  # multi-character symbol
        ],
    )
    def test_invalid_custom_symbols_raise(self, bad_symbols: list[str]) -> None:
        with pytest.raises(ValueError):
            SymbolicEncoder(n_bins=3, symbols=bad_symbols)


class TestZeroDataLeakageAndReproducibility:
    """Guarantee strict fit/transform isolation and deterministic behavior."""

    @pytest.mark.parametrize("encoder_cls", [BinaryEncoder, GrayCodeEncoder, SymbolicEncoder])
    def test_transform_before_fit_raises(self, encoder_cls: type[BaseEncoder]) -> None:
        encoder = encoder_cls(n_bins=4)
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert not encoder.is_fitted
        with pytest.raises(NotFittedError):
            encoder.transform(X)
        with pytest.raises(NotFittedError):
            _ = encoder.bin_edges_

    @pytest.mark.parametrize("encoder_cls", [BinaryEncoder, GrayCodeEncoder, SymbolicEncoder])
    def test_transform_never_mutates_bin_edges_on_test_outliers(
        self, encoder_cls: type[BaseEncoder]
    ) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(80, 3))
        X_test = np.array([[-1e6, 0.0, 1e6], [1e6, -1e6, 0.5]])

        encoder = encoder_cls(n_bins=4, strategy="uniform", random_seed=42)
        encoder.fit(X_train)
        edges_before = [edges.copy() for edges in encoder.bin_edges_]

        encoded_test = encoder.transform(X_test)
        edges_after = [edges.copy() for edges in encoder.bin_edges_]

        # Bin edges must be bit-for-bit unchanged after transforming extreme test data
        for before, after in zip(edges_before, edges_after, strict=True):
            np.testing.assert_array_equal(before, after)

        # Extreme values should clip cleanly to lowest (0) and highest (n_bins - 1) bins
        expected_low = encoder.encode_bin(0)
        expected_high = encoder.encode_bin(3)
        step = encoder.symbols_per_feature
        assert encoded_test[0][:step] == expected_low
        assert encoded_test[0][2 * step : 3 * step] == expected_high

        # Confirm bin edges differ from leaking X_test into fit
        leaked_encoder = encoder_cls(n_bins=4, strategy="uniform", random_seed=42)
        leaked_encoder.fit(np.vstack([X_train, X_test]))
        assert not np.allclose(edges_before[0], leaked_encoder.bin_edges_[0])

    def test_bin_edges_property_returns_defensive_copies(self) -> None:
        X_train = np.array([[0.0], [1.0], [2.0], [3.0]])
        encoder = GrayCodeEncoder(n_bins=4, strategy="uniform")
        encoder.fit(X_train)

        edges_copy = encoder.bin_edges_
        edges_copy[0][:] = 999.0
        assert not np.allclose(encoder.bin_edges_[0], 999.0)

    @pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
    @pytest.mark.parametrize("encoder_cls", [BinaryEncoder, GrayCodeEncoder, SymbolicEncoder])
    def test_all_strategies_reproducible_with_random_seed(
        self,
        strategy: str,
        encoder_cls: type[BaseEncoder],
    ) -> None:
        rng = np.random.default_rng(7)
        X_train = rng.normal(size=(120, 4))
        X_test = rng.normal(size=(25, 4))

        enc_a = encoder_cls(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        enc_b = encoder_cls(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]

        train_a = enc_a.fit_transform(X_train)
        train_b = enc_b.fit_transform(X_train)
        test_a = enc_a.transform(X_test)
        test_b = enc_b.transform(X_test)

        assert train_a == train_b
        assert test_a == test_b
        expected_len = X_train.shape[1] * enc_a.symbols_per_feature
        assert all(len(s) == expected_len for s in train_a)
        assert all(len(s) == expected_len for s in test_a)


class TestValidationAndFactory:
    """Verify input validation, edge cases, and encoder factory."""

    @pytest.mark.parametrize("bad_bins", [0, 1, -4, True, 2.5])
    def test_invalid_n_bins_raises(self, bad_bins: object) -> None:
        with pytest.raises(ValueError):
            BinaryEncoder(n_bins=bad_bins)  # type: ignore[arg-type]

    def test_invalid_strategy_raises(self) -> None:
        with pytest.raises(ValueError):
            GrayCodeEncoder(n_bins=4, strategy="invalid")  # type: ignore[arg-type]

    def test_invalid_bin_index_raises(self) -> None:
        enc = GrayCodeEncoder(n_bins=4)
        with pytest.raises(ValueError):
            enc.encode_bin(-1)
        with pytest.raises(ValueError):
            enc.encode_bin(4)
        with pytest.raises(TypeError):
            enc.encode_bin(True)

    def test_invalid_feature_matrices_raise(self) -> None:
        enc = BinaryEncoder(n_bins=4, strategy="uniform")
        with pytest.raises(ValueError):
            enc.fit(np.array([1.0, 2.0, 3.0]))  # 1D
        with pytest.raises(ValueError):
            enc.fit(np.empty((0, 2)))  # empty fit
        with pytest.raises(ValueError):
            enc.fit(np.array([[1.0, np.nan], [2.0, 3.0]]))  # NaN

        enc.fit(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
        with pytest.raises(ValueError):
            enc.transform(np.array([[1.0, 2.0, 3.0]]))  # wrong feature count
        assert enc.transform(np.empty((0, 2))) == []

    @pytest.mark.parametrize(
        ("name", "expected_cls"),
        [
            ("binary", BinaryEncoder),
            ("gray", GrayCodeEncoder),
            ("gray_code", GrayCodeEncoder),
            ("symbolic", SymbolicEncoder),
        ],
    )
    def test_create_encoder_factory(
        self, name: str, expected_cls: type[BaseEncoder]
    ) -> None:
        enc = create_encoder(name, n_bins=4, strategy="quantile", random_seed=123)
        assert isinstance(enc, expected_cls)
        assert enc.n_bins == 4
        assert enc.strategy == "quantile"
        assert enc.random_seed == 123

    def test_create_encoder_unknown_raises(self) -> None:
        with pytest.raises(ValueError):
            create_encoder("unknown_encoding")
