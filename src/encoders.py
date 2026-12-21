"""Discretization and string encoding for tabular numerical data.

All encoders wrap ``sklearn.preprocessing.KBinsDiscretizer`` with ``encode="ordinal"``
and enforce strict fit/transform separation to guarantee zero data leakage:
discretization bin edges are learned exclusively during ``fit(X_train)`` and never
modified during ``transform(X_val)`` or ``transform(X_test)``.
"""

from __future__ import annotations

import string
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Final, Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import KBinsDiscretizer

DiscretizationStrategy = Literal["uniform", "quantile", "kmeans"]

VALID_STRATEGIES: Final[frozenset[str]] = frozenset({"uniform", "quantile", "kmeans"})
DEFAULT_SYMBOL_ALPHABET: Final[str] = (
    string.ascii_uppercase + string.ascii_lowercase + string.digits
)


def _validate_feature_matrix(X: ArrayLike, *, allow_empty: bool = False) -> np.ndarray:
    """Convert input to a validated 2D finite float64 NumPy array."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {arr.shape}.")
    if arr.shape[1] == 0:
        raise ValueError("Feature matrix must contain at least one feature column.")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError("Feature matrix must contain at least one sample.")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return arr


def _validate_bin_index(bin_index: int, n_bins: int) -> int:
    """Validate that ``bin_index`` is a non-boolean integer within ``[0, n_bins)``."""
    if isinstance(bin_index, bool) or not isinstance(bin_index, (int, np.integer)):
        raise TypeError(f"bin_index must be an integer, got {type(bin_index).__name__}.")
    index = int(bin_index)
    if not (0 <= index < n_bins):
        raise ValueError(f"bin_index must be in [0, {n_bins - 1}], got {index}.")
    return index


class BaseEncoder(ABC):
    """Abstract base class for leakage-free tabular-to-string encoders."""

    def __init__(
        self,
        n_bins: int = 4,
        strategy: DiscretizationStrategy = "quantile",
        random_seed: int = 42,
    ) -> None:
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}.")
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy {strategy!r}. "
                f"Must be one of {sorted(VALID_STRATEGIES)}."
            )
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise TypeError(
                f"random_seed must be an integer, got {type(random_seed).__name__}."
            )

        self.n_bins: int = n_bins
        self.strategy: DiscretizationStrategy = strategy
        self.random_seed: int = random_seed

        self._discretizer: KBinsDiscretizer | None = None
        self._n_features_in: int | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether the underlying discretizer has been fitted on training data."""
        return self._discretizer is not None and self._n_features_in is not None

    @property
    def n_features_in_(self) -> int:
        """Number of input features seen during ``fit``."""
        self._check_is_fitted()
        assert self._n_features_in is not None
        return self._n_features_in

    @property
    def bin_edges_(self) -> tuple[np.ndarray, ...]:
        """Read-only copies of the per-feature bin edges learned during ``fit``."""
        self._check_is_fitted()
        assert self._discretizer is not None
        return tuple(np.array(edges, dtype=np.float64, copy=True) for edges in self._discretizer.bin_edges_)

    @property
    def n_bins_(self) -> tuple[int, ...]:
        """Effective per-feature bin counts learned during ``fit``.

        May be smaller than ``self.n_bins`` when a feature is constant or has
        too few unique values / duplicate quantiles.
        """
        self._check_is_fitted()
        assert self._discretizer is not None
        return tuple(max(1, int(count)) for count in self._discretizer.n_bins_)

    @property
    @abstractmethod
    def alphabet(self) -> tuple[str, ...]:
        """Ordered finite alphabet of output symbols produced by this encoder."""

    @property
    def alphabet_size(self) -> int:
        """Theoretical encoder alphabet size ``|Sigma|`` expected by learners."""
        return len(self.alphabet)

    @property
    @abstractmethod
    def symbols_per_feature(self) -> int:
        """Number of output characters emitted for each input feature."""

    @abstractmethod
    def encode_bin(self, bin_index: int) -> str:
        """Encode a single discrete bin index in ``[0, n_bins)`` to its string code."""

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError(
                f"{type(self).__name__} instance is not fitted yet. "
                "Call 'fit' on training data before calling 'transform'."
            )

    def fit(self, X: ArrayLike) -> Self:
        """Fit ``KBinsDiscretizer`` strictly on training features ``X``.

        Args:
            X: 2D array-like of shape ``(n_samples, n_features)`` from the training set.

        Returns:
            ``self`` for method chaining.
        """
        X_arr = _validate_feature_matrix(X, allow_empty=False)
        effective_n_bins: int | list[int] = self.n_bins
        if self.strategy == "kmeans":
            per_feature_bins: list[int] = []
            for col_idx in range(X_arr.shape[1]):
                n_unique = int(np.unique(X_arr[:, col_idx]).size)
                if 1 < n_unique < self.n_bins:
                    warnings.warn(
                        f"Feature {col_idx} has only {n_unique} unique values "
                        f"(< n_bins={self.n_bins}); reducing k-means bins for "
                        f"feature {col_idx} to {n_unique}.",
                        UserWarning,
                        stacklevel=2,
                    )
                    per_feature_bins.append(n_unique)
                else:
                    # Constant features (n_unique == 1) are delegated to
                    # KBinsDiscretizer so they emit its standard warning and
                    # collapse cleanly to 1 bin.
                    per_feature_bins.append(self.n_bins)
            effective_n_bins = per_feature_bins

        discretizer = KBinsDiscretizer(
            n_bins=effective_n_bins,
            encode="ordinal",
            strategy=self.strategy,
            random_state=self.random_seed,
        )
        discretizer.fit(X_arr)
        self._discretizer = discretizer
        self._n_features_in = int(X_arr.shape[1])
        return self

    def discretize(self, X: ArrayLike) -> np.ndarray:
        """Transform ``X`` into integer bin indices without mutating fitted state."""
        self._check_is_fitted()
        assert self._discretizer is not None
        assert self._n_features_in is not None

        X_arr = _validate_feature_matrix(X, allow_empty=True)
        if X_arr.shape[1] != self._n_features_in:
            raise ValueError(
                f"Expected {self._n_features_in} features, got {X_arr.shape[1]}."
            )
        if X_arr.shape[0] == 0:
            return np.empty((0, self._n_features_in), dtype=np.int64)

        ordinal_bins = self._discretizer.transform(X_arr)
        return np.asarray(ordinal_bins, dtype=np.int64)

    def transform(self, X: ArrayLike) -> list[str]:
        """Encode numerical feature rows into fixed-length strings.

        Args:
            X: 2D array-like of shape ``(n_samples, n_features)``.

        Returns:
            List of encoded strings, one per row of ``X``.
        """
        bin_matrix = self.discretize(X)
        lookup = [self.encode_bin(i) for i in range(self.n_bins)]
        return ["".join(lookup[int(bin_idx)] for bin_idx in row) for row in bin_matrix]

    def fit_transform(self, X: ArrayLike) -> list[str]:
        """Fit on training features ``X`` and return their encoded strings."""
        return self.fit(X).transform(X)

    def transform_sequences(self, X: ArrayLike) -> list[tuple[str, ...]]:
        """Encode ``X`` as tuples of single-character symbols for AALpy learners."""
        return [tuple(encoded) for encoded in self.transform(X)]


class BinaryEncoder(BaseEncoder):
    """Encode each discretized bin index as a fixed-width unsigned binary string."""

    def __init__(
        self,
        n_bins: int = 4,
        strategy: DiscretizationStrategy = "quantile",
        random_seed: int = 42,
    ) -> None:
        super().__init__(n_bins=n_bins, strategy=strategy, random_seed=random_seed)
        self.bit_width: int = (self.n_bins - 1).bit_length()

    @property
    def alphabet(self) -> tuple[str, ...]:
        return ("0", "1")

    @property
    def symbols_per_feature(self) -> int:
        return self.bit_width

    def encode_bin(self, bin_index: int) -> str:
        index = _validate_bin_index(bin_index, self.n_bins)
        return format(index, f"0{self.bit_width}b")


class GrayCodeEncoder(BaseEncoder):
    """Encode each discretized bin index as a fixed-width reflected binary Gray code.

    Adjacent bins ``b`` and ``b + 1`` always differ by exactly 1 bit, preserving
    ordinal proximity in Hamming distance.
    """

    def __init__(
        self,
        n_bins: int = 4,
        strategy: DiscretizationStrategy = "quantile",
        random_seed: int = 42,
    ) -> None:
        super().__init__(n_bins=n_bins, strategy=strategy, random_seed=random_seed)
        self.bit_width: int = (self.n_bins - 1).bit_length()

    @property
    def alphabet(self) -> tuple[str, ...]:
        return ("0", "1")

    @property
    def symbols_per_feature(self) -> int:
        return self.bit_width

    def encode_bin(self, bin_index: int) -> str:
        index = _validate_bin_index(bin_index, self.n_bins)
        gray_value = index ^ (index >> 1)
        return format(gray_value, f"0{self.bit_width}b")


class SymbolicEncoder(BaseEncoder):
    """Encode each discretized bin index as a single distinct symbolic character."""

    def __init__(
        self,
        n_bins: int = 4,
        strategy: DiscretizationStrategy = "quantile",
        random_seed: int = 42,
        symbols: Sequence[str] | None = None,
    ) -> None:
        super().__init__(n_bins=n_bins, strategy=strategy, random_seed=random_seed)
        raw_symbols = DEFAULT_SYMBOL_ALPHABET if symbols is None else symbols
        symbol_tuple = tuple(raw_symbols)

        if any(not isinstance(sym, str) or len(sym) != 1 for sym in symbol_tuple):
            raise ValueError("All symbols in SymbolicEncoder must be single characters.")
        if len(set(symbol_tuple)) != len(symbol_tuple):
            raise ValueError("Symbols in SymbolicEncoder must be unique.")
        if len(symbol_tuple) < self.n_bins:
            raise ValueError(
                f"SymbolicEncoder requires at least {self.n_bins} unique symbols, "
                f"got {len(symbol_tuple)}."
            )

        self._symbols: tuple[str, ...] = symbol_tuple[: self.n_bins]

    @property
    def alphabet(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def symbols_per_feature(self) -> int:
        return 1

    def encode_bin(self, bin_index: int) -> str:
        index = _validate_bin_index(bin_index, self.n_bins)
        return self._symbols[index]


def create_encoder(
    encoding: str,
    n_bins: int = 4,
    strategy: DiscretizationStrategy = "quantile",
    random_seed: int = 42,
) -> BaseEncoder:
    """Instantiate an encoder by name (``'binary'``, ``'gray'``, or ``'symbolic'``)."""
    normalized = encoding.strip().lower().replace("-", "_")
    mapping: dict[str, type[BaseEncoder]] = {
        "binary": BinaryEncoder,
        "gray": GrayCodeEncoder,
        "gray_code": GrayCodeEncoder,
        "symbolic": SymbolicEncoder,
    }
    if normalized not in mapping:
        raise ValueError(
            f"Unsupported encoding {encoding!r}. "
            "Supported encodings: 'binary', 'gray', 'symbolic'."
        )
    return mapping[normalized](
        n_bins=n_bins,
        strategy=strategy,
        random_seed=random_seed,
    )
