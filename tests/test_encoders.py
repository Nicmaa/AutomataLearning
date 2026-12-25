"""Unit tests for discretization and string encoders in ``src/encoders.py``."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from src.encoders import (
    BaseEncoder,
    BinaryEncoder,
    GrayCodeEncoder,
    SymbolicEncoder,
    VerticalPositionalEncoder,
    compute_feature_order,
    create_encoder,
)


def hamming_distance(a: str, b: str) -> int:
    """Return the Hamming distance between two equal-length strings."""
    assert len(a) == len(b)
    return sum(ch_a != ch_b for ch_a, ch_b in zip(a, b, strict=True))


class TestGrayCodeEncoder:
    """Verify Gray code mathematical properties and end-to-end encoding."""

    @pytest.mark.parametrize("n_bins", [2, 3, 4, 5, 7, 8, 9, 12, 16, 32])
    def test_adjacent_bins_differ_by_exactly_one_bit(self, n_bins: int) -> None:
        encoder = GrayCodeEncoder(n_bins=n_bins)
        expected_width = math.ceil(math.log2(n_bins))
        assert encoder.bit_width == expected_width
        assert encoder.symbols_per_feature == expected_width
        assert encoder.alphabet == ("0", "1")
        assert encoder.alphabet_size == 2

        codes = [encoder.encode_bin(i) for i in range(n_bins)]

        # All codes must be unique and have identical fixed bit width
        assert len(set(codes)) == n_bins
        assert all(len(code) == expected_width for code in codes)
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
        assert enc4.alphabet_size == 2
        assert [enc4.encode_bin(i) for i in range(4)] == ["00", "01", "10", "11"]

        enc5 = BinaryEncoder(n_bins=5)
        assert enc5.bit_width == math.ceil(math.log2(5)) == 3
        assert enc5.alphabet_size == 2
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
        assert encoder.alphabet_size == 4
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
        with pytest.raises(NotFittedError):
            _ = encoder.n_bins_

    @pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
    @pytest.mark.parametrize("encoder_cls", [BinaryEncoder, GrayCodeEncoder, SymbolicEncoder])
    def test_transform_never_mutates_bin_edges_on_test_outliers(
        self,
        strategy: str,
        encoder_cls: type[BaseEncoder],
    ) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(80, 3))
        X_test = np.array([[-1e6, 0.0, 1e6], [1e6, -1e6, 0.5]])

        encoder = encoder_cls(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        encoder.fit(X_train)
        edges_before = [edges.copy() for edges in encoder.bin_edges_]

        encoded_test = encoder.transform(X_test)
        edges_after = [edges.copy() for edges in encoder.bin_edges_]

        # Bin edges must be bit-for-bit unchanged after transforming extreme test data
        for before, after in zip(edges_before, edges_after, strict=True):
            np.testing.assert_array_equal(before, after)

        # Extreme values should clip cleanly to lowest (0) and highest (n_bins_[j] - 1) bins
        expected_low = encoder.encode_bin(0)
        expected_high = encoder.encode_bin(encoder.n_bins_[2] - 1)
        step = encoder.symbols_per_feature
        assert encoded_test[0][:step] == expected_low
        assert encoded_test[0][2 * step : 3 * step] == expected_high

        # Confirm bin edges differ from leaking X_test into fit
        leaked_encoder = encoder_cls(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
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


class TestDiscretizerEdgeCases:
    """Verify KBinsDiscretizer behavior on degenerate, sparse, and small inputs."""

    @pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
    @pytest.mark.parametrize("encoder_cls", [BinaryEncoder, GrayCodeEncoder, SymbolicEncoder])
    def test_constant_feature_warns_and_collapses_to_single_bin(
        self,
        strategy: str,
        encoder_cls: type[BaseEncoder],
    ) -> None:
        X_train = np.array([[5.0, 0.0], [5.0, 1.0], [5.0, 2.0], [5.0, 3.0], [5.0, 4.0]])
        X_test = np.array([[-100.0, 0.5], [5.0, 2.0], [100.0, 3.5]])

        encoder = encoder_cls(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        with pytest.warns(UserWarning, match="constant"):
            encoder.fit(X_train)

        assert encoder.n_bins_ == (1, 4)
        # Theoretical alphabet_size remains invariant despite bin reduction
        expected_sigma = 4 if encoder_cls is SymbolicEncoder else 2
        assert encoder.alphabet_size == expected_sigma

        test_bins = encoder.discretize(X_test)
        assert np.all(test_bins[:, 0] == 0)
        encoded = encoder.transform(X_test)
        assert all(len(s) == 2 * encoder.symbols_per_feature for s in encoded)

    @pytest.mark.parametrize("strategy", ["quantile", "kmeans"])
    def test_few_unique_values_warns_and_reports_reduced_n_bins(
        self, strategy: str
    ) -> None:
        # Column 0 has only 2 unique values while n_bins=4
        X_train = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 2.0],
                [1.0, 3.0],
                [1.0, 4.0],
                [1.0, 5.0],
            ]
        )
        encoder = GrayCodeEncoder(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        with pytest.warns(UserWarning):
            encoder.fit(X_train)

        assert encoder.n_bins_ == (2, 4)
        assert encoder.alphabet_size == 2
        encoded = encoder.transform(X_train)
        assert all(len(s) == 4 for s in encoded)
        assert all(set(s) <= {"0", "1"} for s in encoded)

    @pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
    def test_fewer_samples_than_n_bins_does_not_crash(self, strategy: str) -> None:
        X_train = np.array([[0.0, 10.0], [1.0, 20.0]])
        encoder = GrayCodeEncoder(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            encoder.fit(X_train)

        if strategy == "uniform":
            assert encoder.n_bins_ == (4, 4)
            assert len(caught) == 0
        else:
            assert encoder.n_bins_ == (2, 2)
            assert len(caught) >= 1

        encoded = encoder.transform(X_train)
        assert len(encoded) == 2
        assert all(len(s) == 4 for s in encoded)

    def test_uniform_empty_middle_bins_handle_unseen_test_values(self) -> None:
        # Gap in training data leaves uniform middle bins [25, 50) and [50, 75) empty
        X_train = np.array([[0.0], [0.1], [0.2], [100.0]])
        X_test = np.array([[0.0], [30.0], [60.0], [90.0]])

        encoder = GrayCodeEncoder(n_bins=4, strategy="uniform", random_seed=42)
        encoder.fit(X_train)

        assert encoder.n_bins_ == (4,)
        assert encoder.discretize(X_train).ravel().tolist() == [0, 0, 0, 3]
        assert encoder.discretize(X_test).ravel().tolist() == [0, 1, 2, 3]
        assert encoder.transform(X_test) == ["00", "01", "11", "10"]

    @pytest.mark.parametrize("strategy", ["quantile", "kmeans"])
    def test_near_constant_feature_reports_positive_effective_bin_count(
        self, strategy: str
    ) -> None:
        # Total span (3e-10) is below sklearn's 1e-8 bin-width threshold
        X_train = np.array([[0.0], [1e-10], [2e-10], [3e-10]])
        encoder = SymbolicEncoder(n_bins=4, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        with pytest.warns(UserWarning):
            encoder.fit(X_train)

        assert encoder.n_bins_ == (1,)
        assert encoder.alphabet_size == 4
        assert encoder.discretize(X_train).ravel().tolist() == [0, 0, 0, 0]
        assert encoder.transform(X_train) == ["A", "A", "A", "A"]


class TestVerticalPositionalEncoder:
    """Verify KBinsDiscretizer-backed vertical positional encoding, parity, and edge cases."""

    @pytest.mark.parametrize("strategy", ["uniform", "quantile"])
    @pytest.mark.parametrize(
        ("base", "precision"),
        [(2, 1), (2, 2), (2, 3), (2, 4), (10, 1)],
    )
    @pytest.mark.parametrize("mode", ["tuple", "flat"])
    def test_horizontal_and_vertical_share_exact_bin_matrix(
        self,
        strategy: str,
        base: int,
        precision: int,
        mode: str,
    ) -> None:
        """At equal (L, strategy, fold), horizontal and vertical encoders must start
        from the exact same integer bin-index matrix, and base-b digits must
        reconstruct those exact bin indices.
        """
        rng = np.random.default_rng(123)
        X_train = rng.normal(loc=1.5, scale=2.0, size=(90, 4))
        X_test = rng.normal(loc=1.5, scale=2.5, size=(30, 4))
        L = base**precision

        horiz = BinaryEncoder(n_bins=L, strategy=strategy, random_seed=42)  # type: ignore[arg-type]
        vert = VerticalPositionalEncoder(
            base=base,
            precision=precision,
            mode=mode,  # type: ignore[arg-type]
            discretization=strategy,  # type: ignore[arg-type]
            random_seed=42,
        )

        horiz.fit(X_train)
        vert.fit(X_train)

        # Identical learned bin edges and effective bin counts
        assert horiz.n_bins_ == vert.n_bins_
        for h_edges, v_edges in zip(horiz.bin_edges_, vert.bin_edges_, strict=True):
            np.testing.assert_array_equal(h_edges, v_edges)

        # Exact identical bin-index matrices on both train and test
        h_train_bins = horiz.discretize(X_train)
        v_train_bins = vert.discretize(X_train)
        h_test_bins = horiz.discretize(X_test)
        v_test_bins = vert.discretize(X_test)
        np.testing.assert_array_equal(h_train_bins, v_train_bins)
        np.testing.assert_array_equal(h_test_bins, v_test_bins)

        # Reconstructing base-b digits from vertical sequences yields the exact bin matrix
        seqs = vert.transform_sequences(X_test)
        n_features = X_test.shape[1]
        reconstructed = np.zeros_like(v_test_bins)
        for i, seq in enumerate(seqs):
            if mode == "tuple":
                assert len(seq) == precision
                for pos, token in enumerate(seq):
                    parts = [int(d) for d in token.split("_")]
                    assert len(parts) == n_features
                    for feat, digit in enumerate(parts):
                        reconstructed[i, feat] = reconstructed[i, feat] * base + digit
            else:
                assert len(seq) == precision * n_features
                for pos in range(precision):
                    for feat in range(n_features):
                        digit = int(seq[pos * n_features + feat])
                        reconstructed[i, feat] = reconstructed[i, feat] * base + digit

        np.testing.assert_array_equal(reconstructed, h_test_bins)

    def test_exact_uniform_decomposition_tuple_and_flat(self) -> None:
        # Uniform edges on [0, 8] with L=8 -> bins [0..7] at centers 0.5, 1.5, ..., 7.5
        X_train = np.array([[0.0, 0.0], [8.0, 8.0]])
        # Sample [6.5, 2.5] -> bin indices [6, 2] -> binary 110 and 010
        X_probe = np.array([[6.5, 2.5]])

        enc_tuple = VerticalPositionalEncoder(
            base=2, precision=3, mode="tuple", discretization="uniform"
        ).fit(X_train)
        assert enc_tuple.alphabet_size == 4
        assert enc_tuple.n_features_in_ == 2
        assert enc_tuple.discretize(X_probe).tolist() == [[6, 2]]
        assert enc_tuple.transform_sequences(X_probe) == [("1_0", "1_1", "0_0")]

        enc_flat = VerticalPositionalEncoder(
            base=2, precision=3, mode="flat", discretization="uniform"
        ).fit(X_train)
        assert enc_flat.alphabet_size == 2
        assert enc_flat.transform_sequences(X_probe) == [
            ("1", "0", "1", "1", "0", "0")
        ]

    def test_base10_uniform_decomposition_tuple_and_flat(self) -> None:
        # Uniform edges on [0, 100] with L=100 -> bin center k + 0.5 maps cleanly to bin k
        X_train = np.array([[0.0, 0.0], [100.0, 100.0]])
        X_probe = np.array([[35.5, 20.5]])

        enc_tuple = VerticalPositionalEncoder(
            base=10, precision=2, mode="tuple", discretization="uniform"
        ).fit(X_train)
        assert enc_tuple.alphabet_size == 100
        assert enc_tuple.discretize(X_probe).tolist() == [[35, 20]]
        assert enc_tuple.transform_sequences(X_probe) == [("3_2", "5_0")]

        enc_flat = VerticalPositionalEncoder(
            base=10, precision=2, mode="flat", discretization="uniform"
        ).fit(X_train)
        assert enc_flat.alphabet_size == 10
        assert enc_flat.transform_sequences(X_probe) == [("3", "2", "5", "0")]

    @pytest.mark.parametrize("discretization", ["uniform", "quantile"])
    @pytest.mark.parametrize("mode", ["tuple", "flat"])
    def test_zero_data_leakage_bin_edges_immutable_on_test(
        self, discretization: str, mode: str
    ) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(80, 2))
        X_test = np.array([[-1e6, 1e6], [1e6, -1e6], [0.0, 0.0]])

        enc = VerticalPositionalEncoder(
            base=2,
            precision=2,
            mode=mode,  # type: ignore[arg-type]
            discretization=discretization,  # type: ignore[arg-type]
            random_seed=42,
        )
        enc.fit(X_train)
        edges_before = [edges.copy() for edges in enc.bin_edges_]

        # Mutating returned defensive copies must not alter internal state
        edges_copy = enc.bin_edges_
        edges_copy[0][:] = 999.0
        for before, current in zip(edges_before, enc.bin_edges_, strict=True):
            np.testing.assert_array_equal(before, current)

        seqs = enc.transform_sequences(X_test)
        for before, after in zip(edges_before, enc.bin_edges_, strict=True):
            np.testing.assert_array_equal(before, after)

        # Outliers clip cleanly to bin 0 ("00") and bin 3 ("11")
        if mode == "tuple":
            assert seqs[0] == ("0_1", "0_1")
            assert seqs[1] == ("1_0", "1_0")
        else:
            assert seqs[0] == ("0", "1", "0", "1")
            assert seqs[1] == ("1", "0", "1", "0")

        # Leaking X_test into fit changes bin edges
        leaked = VerticalPositionalEncoder(
            base=2,
            precision=2,
            mode=mode,  # type: ignore[arg-type]
            discretization=discretization,  # type: ignore[arg-type]
            random_seed=42,
        ).fit(np.vstack([X_train, X_test]))
        assert not np.allclose(edges_before[0], leaked.bin_edges_[0])

    @pytest.mark.parametrize("discretization", ["uniform", "quantile"])
    def test_constant_feature_collapses_to_zero_digits(
        self, discretization: str
    ) -> None:
        X_train = np.array([[5.0, 0.0], [5.0, 2.0], [5.0, 4.0], [5.0, 8.0]])
        X_test = np.array([[-100.0, 1.0], [5.0, 7.0], [100.0, 7.0]])

        enc = VerticalPositionalEncoder(
            base=2,
            precision=2,
            mode="tuple",
            discretization=discretization,  # type: ignore[arg-type]
        )
        with pytest.warns(UserWarning, match="constant"):
            enc.fit(X_train)

        assert enc.n_bins_[0] == 1
        bins = enc.discretize(X_test)
        assert np.all(bins[:, 0] == 0)
        seqs = enc.transform_sequences(X_test)
        for seq in seqs:
            assert all(tok.startswith("0_") for tok in seq)

    def test_validation_and_not_fitted_errors(self) -> None:
        with pytest.raises(ValueError, match="base"):
            VerticalPositionalEncoder(base=1, precision=2)
        with pytest.raises(ValueError, match="base"):
            VerticalPositionalEncoder(base=True, precision=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="precision"):
            VerticalPositionalEncoder(base=2, precision=0)
        with pytest.raises(ValueError, match="mode"):
            VerticalPositionalEncoder(base=2, precision=2, mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="discretization"):
            VerticalPositionalEncoder(
                base=2, precision=2, discretization="kmeans"  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="random_seed"):
            VerticalPositionalEncoder(base=2, precision=2, random_seed=True)  # type: ignore[arg-type]

        enc_tuple = VerticalPositionalEncoder(base=2, precision=2, mode="tuple")
        assert not enc_tuple.is_fitted
        with pytest.raises(NotFittedError):
            enc_tuple.transform_sequences(np.array([[0.5]]))
        with pytest.raises(NotFittedError):
            enc_tuple.discretize(np.array([[0.5]]))
        with pytest.raises(NotFittedError):
            _ = enc_tuple.bin_edges_
        with pytest.raises(NotFittedError):
            _ = enc_tuple.n_bins_
        with pytest.raises(NotFittedError):
            _ = enc_tuple.alphabet_size

        enc_flat = VerticalPositionalEncoder(base=2, precision=2, mode="flat")
        assert enc_flat.alphabet_size == 2

        enc_tuple.fit(np.array([[0.0, 0.0], [1.0, 1.0]]))
        assert enc_tuple.transform_sequences(np.empty((0, 2))) == []
        with pytest.raises(ValueError, match="Expected 2 features"):
            enc_tuple.transform_sequences(np.array([[0.5, 0.5, 0.5]]))

    @pytest.mark.parametrize("discretization", ["uniform", "quantile"])
    @pytest.mark.parametrize("mode", ["tuple", "flat"])
    def test_alphabet_size_consistency_with_learners_transition_density(
        self, discretization: str, mode: str
    ) -> None:
        """Verify alphabet_size (b^d for tuple, b for flat) matches learner transition_density."""
        from src.learners import AlergiaLearner, RPNIMooreLearner

        rng = np.random.default_rng(42)
        X = np.vstack(
            [
                rng.uniform(0.0, 0.45, size=(12, 3)),
                rng.uniform(0.55, 1.0, size=(12, 3)),
            ]
        )
        y = np.array([0] * 12 + [1] * 12, dtype=np.int64)

        enc = VerticalPositionalEncoder(
            base=2,
            precision=2,
            mode=mode,  # type: ignore[arg-type]
            discretization=discretization,  # type: ignore[arg-type]
            random_seed=42,
        )
        seqs = enc.fit_transform_sequences(X)
        expected_sigma = 2**3 if mode == "tuple" else 2
        assert enc.alphabet_size == expected_sigma

        moore = RPNIMooreLearner(alphabet_size=enc.alphabet_size, random_seed=42)
        moore.fit(seqs, y)
        m_struct = moore.get_structural_metrics()
        assert m_struct.transition_density is not None
        assert 0.0 <= m_struct.transition_density <= 1.0
        assert m_struct.transition_density == pytest.approx(
            m_struct.n_transitions / (m_struct.n_states * expected_sigma)
        )

        alergia = AlergiaLearner(alphabet_size=enc.alphabet_size, random_seed=42)
        alergia.fit(seqs, y)
        a_struct = alergia.get_structural_metrics()
        assert a_struct.transition_density is not None
        assert 0.0 <= a_struct.transition_density <= 1.0


class TestComputeFeatureOrder:
    """Verify leakage-free deterministic feature ordering strategies."""

    def test_original_and_random_strategies(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 5))
        y = np.array([0] * 15 + [1] * 15, dtype=np.int64)

        orig = compute_feature_order(X, y, strategy="original", random_seed=42)
        np.testing.assert_array_equal(orig, np.array([0, 1, 2, 3, 4], dtype=np.int64))

        rand1 = compute_feature_order(X, y, strategy="random", random_seed=42)
        rand2 = compute_feature_order(X, y, strategy="random", random_seed=42)
        expected_rand = np.random.default_rng(42).permutation(5).astype(np.int64)
        np.testing.assert_array_equal(rand1, expected_rand)
        np.testing.assert_array_equal(rand1, rand2)

    def test_mutual_info_ranks_informative_features_and_breaks_ties_deterministically(
        self,
    ) -> None:
        # Feature 2 strongly separates y; features 0 and 1 are identical constants (MI == 0)
        # -> tie between 0 and 1 must break by ascending index (0 before 1).
        rng = np.random.default_rng(7)
        y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
        f_const = np.zeros(60, dtype=np.float64)
        f_strong = np.where(y == 0, -5.0, 5.0) + rng.normal(0.0, 0.1, size=60)
        f_medium = np.where(y == 0, -1.0, 1.0) + rng.normal(0.0, 1.0, size=60)
        X = np.column_stack([f_const, f_const, f_strong, f_medium])

        order1 = compute_feature_order(X, y, strategy="mutual_info", random_seed=42)
        order2 = compute_feature_order(X, y, strategy="mutual_info", random_seed=42)
        np.testing.assert_array_equal(order1, order2)
        assert order1[0] == 2
        assert order1[1] == 3
        # Tied zero-MI columns 0 and 1 must appear in ascending index order
        assert order1[2:].tolist() == [0, 1]

    def test_mutual_info_validation_errors(self) -> None:
        X = np.array([[0.0, 1.0], [1.0, 2.0]])
        y = np.array([0, 1], dtype=np.int64)

        with pytest.raises(ValueError, match="feature_order"):
            compute_feature_order(X, y, strategy="invalid")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="random_seed"):
            compute_feature_order(X, y, strategy="random", random_seed=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="same length"):
            compute_feature_order(X, np.array([0]), strategy="original")
        with pytest.raises(ValueError, match="at least 2"):
            compute_feature_order(
                np.array([[0.0, 1.0]]), np.array([0]), strategy="mutual_info"
            )
