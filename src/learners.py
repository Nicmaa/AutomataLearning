"""Unified passive automata learners (AALpy) and DecisionTree baselines.

Learners are strictly decoupled from ``BaseEncoder``: each learner declares its
expected ``input_representation`` (``"sequences"``, ``"discretized"``, or
``"raw"``), accepts already-transformed inputs, and returns explicit
``PredictionResult`` and ``StructuralMetrics`` instances.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
from aalpy.automata import Dfa, MarkovChain, MooreMachine
from aalpy.learning_algs import run_Alergia, run_RPNI
from numpy.typing import ArrayLike
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from src.metrics import (
    PredictionResult,
    StructuralMetrics,
    aggregate_markov_chain_metrics,
    compute_decision_tree_metrics,
    compute_deterministic_automaton_metrics,
    compute_markov_chain_metrics,
)

InputRepresentation = Literal["sequences", "discretized", "raw"]
RPNIAlgorithm = Literal["gsm", "classic"]
InputCompleteness = Literal["sink_state", "self_loop"] | None
TreeCriterion = Literal["gini", "entropy", "log_loss"]

DEFAULT_START_SYMBOL = "__START__"

__all__ = [
    "AlergiaLearner",
    "BaseLearner",
    "DecisionTreeLearner",
    "InputCompleteness",
    "InputRepresentation",
    "PredictionResult",
    "RPNIAlgorithm",
    "RPNIDFALearner",
    "RPNIMooreLearner",
    "StructuralMetrics",
    "TreeCriterion",
    "create_learner",
]


def _validate_random_seed(random_seed: int) -> int:
    """Validate that ``random_seed`` is a non-boolean integer."""
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError(
            f"random_seed must be an integer, got {type(random_seed).__name__}."
        )
    return random_seed


def _validate_optional_alphabet_size(alphabet_size: int | None) -> int | None:
    """Validate optional theoretical encoder alphabet size ``|Sigma|``."""
    if alphabet_size is None:
        return None
    if isinstance(alphabet_size, bool) or not isinstance(alphabet_size, int):
        raise TypeError(
            f"alphabet_size must be an int or None, got {type(alphabet_size).__name__}."
        )
    if alphabet_size < 1:
        raise ValueError(f"alphabet_size must be >= 1, got {alphabet_size}.")
    return alphabet_size


def _validate_targets(y: ArrayLike) -> np.ndarray:
    """Validate 1D non-empty integer target array."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D target array, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("Target array must contain at least one sample.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(
            f"Target labels must be integers (not bool/float), got dtype {arr.dtype}."
        )
    return arr.astype(np.int64, copy=False)


def _validate_sequences(
    X: Sequence[Sequence[str]],
    *,
    allow_empty: bool = False,
) -> list[tuple[str, ...]]:
    """Convert input sequence collection into validated tuples of string symbols."""
    if isinstance(X, (str, bytes)):
        raise TypeError(
            "Expected a collection of symbol sequences, not a single str/bytes."
        )
    sequences: list[tuple[str, ...]] = []
    for idx, seq in enumerate(X):
        if isinstance(seq, bytes):
            raise TypeError(f"Sequence at index {idx} must contain str symbols, not bytes.")
        seq_tuple = tuple(seq)
        if any(not isinstance(sym, str) for sym in seq_tuple):
            raise TypeError(
                f"All symbols in sequence at index {idx} must be strings."
            )
        sequences.append(seq_tuple)

    if not allow_empty and len(sequences) == 0:
        raise ValueError("Input sequence list must contain at least one sample.")
    return sequences


def _validate_feature_matrix(
    X: ArrayLike,
    *,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate a 2D finite numeric feature matrix for DecisionTree learners."""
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


def _resolve_alphabet_size(
    alphabet_size: int | None,
    sequences: Sequence[tuple[str, ...]],
) -> int:
    """Return validated effective alphabet size ``|Sigma|``.

    When an explicit theoretical ``alphabet_size`` is provided, verifies it is
    at least as large as the number of distinct symbols observed in
    ``sequences``. Otherwise infers the observed alphabet size (at least 1).
    """
    observed = {sym for seq in sequences for sym in seq}
    if alphabet_size is not None:
        if len(observed) > alphabet_size:
            raise ValueError(
                f"alphabet_size ({alphabet_size}) is smaller than the number of "
                f"distinct observed symbols ({len(observed)})."
            )
        return alphabet_size
    return max(1, len(observed))


def _resolve_sequence_conflicts(
    sequences: Sequence[tuple[str, ...]],
    y: np.ndarray,
) -> tuple[list[tuple[tuple[str, ...], int]], float]:
    """Deduplicate identical training sequences via deterministic majority vote.

    Tie-breaking order:
        1. Highest local vote count for that sequence.
        2. Highest global class frequency in ``y``.
        3. Smallest integer ``class_id``.

    Returns:
        A tuple ``(deduplicated_pairs, train_conflict_rate)``, where
        ``train_conflict_rate`` is the fraction of training samples belonging to
        sequences with at least two distinct labels.
    """
    global_counts: Counter[int] = Counter(y.tolist())
    grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for seq, label in zip(sequences, y.tolist(), strict=True):
        grouped[seq].append(int(label))

    deduplicated: list[tuple[tuple[str, ...], int]] = []
    conflicting_samples = 0

    for seq, labels in grouped.items():
        local_counts = Counter(labels)
        if len(local_counts) >= 2:
            conflicting_samples += len(labels)
        winning_label = max(
            local_counts.keys(),
            key=lambda cls: (local_counts[cls], global_counts[cls], -cls),
        )
        deduplicated.append((seq, winning_label))

    conflict_rate = float(conflicting_samples / len(sequences))
    return deduplicated, conflict_rate


class BaseLearner(ABC):
    """Abstract interface for passive automata learners and tree baselines."""

    def __init__(
        self,
        *,
        alphabet_size: int | None = None,
        random_seed: int = 42,
    ) -> None:
        self.alphabet_size: int | None = _validate_optional_alphabet_size(alphabet_size)
        self.random_seed: int = _validate_random_seed(random_seed)
        self._is_fitted: bool = False
        self._train_conflict_rate: float = 0.0

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical learner name used in experiment logs."""

    @property
    @abstractmethod
    def input_representation(self) -> InputRepresentation:
        """Input representation expected by ``fit`` and ``predict``."""

    @property
    @abstractmethod
    def supports_multiclass(self) -> bool:
        """Whether this learner natively supports more than 2 classes."""

    @property
    def is_fitted(self) -> bool:
        """Whether ``fit`` has been called successfully."""
        return self._is_fitted

    @property
    def train_conflict_rate(self) -> float:
        """Fraction of training samples with conflicting labels on identical strings."""
        self._check_is_fitted()
        return self._train_conflict_rate

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(
                f"{type(self).__name__} instance is not fitted yet. "
                "Call 'fit' before calling 'predict' or inspecting metrics."
            )

    @abstractmethod
    def fit(self, X: Any, y: ArrayLike) -> Self:
        """Fit the learner exclusively on training data."""

    @abstractmethod
    def predict(self, X: Any) -> PredictionResult:
        """Predict labels and return explicit rejection mask without crashing."""

    @abstractmethod
    def get_structural_metrics(self) -> StructuralMetrics:
        """Return structural complexity metrics for the fitted model."""

    @abstractmethod
    def get_hyperparams(self) -> dict[str, Any]:
        """Return JSON-serializable effective hyperparameters."""


class _BaseRPNILearner(BaseLearner):
    """Shared validation and hyperparameter handling for AALpy RPNI wrappers."""

    def __init__(
        self,
        *,
        alphabet_size: int | None = None,
        algorithm: RPNIAlgorithm = "gsm",
        input_completeness: InputCompleteness = None,
        random_seed: int = 42,
    ) -> None:
        super().__init__(alphabet_size=alphabet_size, random_seed=random_seed)
        if algorithm not in ("gsm", "classic"):
            raise ValueError(
                f"Invalid RPNI algorithm {algorithm!r}. Expected 'gsm' or 'classic'."
            )
        if input_completeness not in (None, "sink_state", "self_loop"):
            raise ValueError(
                f"Invalid input_completeness {input_completeness!r}. "
                "Expected None, 'sink_state', or 'self_loop'."
            )
        self.algorithm: RPNIAlgorithm = algorithm
        self.input_completeness: InputCompleteness = input_completeness
        self._effective_alphabet_size: int | None = None

    @property
    def input_representation(self) -> InputRepresentation:
        return "sequences"

    def get_hyperparams(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "input_completeness": self.input_completeness,
            "random_seed": self.random_seed,
        }


class RPNIDFALearner(_BaseRPNILearner):
    """Passive DFA learner wrapping ``aalpy.learning_algs.run_RPNI(..., 'dfa')``.

    Supports binary classification only (``supports_multiclass = False``).
    Discretization collisions in training are resolved via deterministic
    majority voting and reported via ``train_conflict_rate``.
    """

    def __init__(
        self,
        alphabet_size: int | None = None,
        algorithm: RPNIAlgorithm = "gsm",
        input_completeness: InputCompleteness = None,
        random_seed: int = 42,
    ) -> None:
        super().__init__(
            alphabet_size=alphabet_size,
            algorithm=algorithm,
            input_completeness=input_completeness,
            random_seed=random_seed,
        )
        self._automaton: Dfa | None = None
        self._neg_class: int | None = None
        self._pos_class: int | None = None

    @property
    def name(self) -> str:
        return "rpni_dfa"

    @property
    def supports_multiclass(self) -> bool:
        return False

    @property
    def automaton(self) -> Dfa:
        """Return the underlying fitted AALpy ``Dfa``."""
        self._check_is_fitted()
        assert self._automaton is not None
        return self._automaton

    def fit(self, X: Sequence[Sequence[str]], y: ArrayLike) -> Self:
        sequences = _validate_sequences(X, allow_empty=False)
        y_arr = _validate_targets(y)
        if len(sequences) != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same length, got {len(sequences)} and {y_arr.shape[0]}."
            )

        classes = sorted(set(y_arr.tolist()))
        if len(classes) != 2:
            raise ValueError(
                f"RPNIDFALearner only supports binary classification (exactly 2 classes), "
                f"got {len(classes)} classes: {classes}."
            )

        effective_alphabet_size = _resolve_alphabet_size(self.alphabet_size, sequences)
        neg_class, pos_class = classes[0], classes[1]
        deduplicated, conflict_rate = _resolve_sequence_conflicts(sequences, y_arr)
        rpni_data = [(seq, label == pos_class) for seq, label in deduplicated]

        automaton = run_RPNI(
            rpni_data,
            automaton_type="dfa",
            algorithm=self.algorithm,
            input_completeness=self.input_completeness,
            print_info=False,
        )
        if automaton is None:
            raise RuntimeError(
                "AALpy run_RPNI returned None despite deterministic deduplication."
            )

        self._automaton = automaton
        self._neg_class = neg_class
        self._pos_class = pos_class
        self._train_conflict_rate = conflict_rate
        self._effective_alphabet_size = effective_alphabet_size
        self._is_fitted = True
        return self

    def predict(self, X: Sequence[Sequence[str]]) -> PredictionResult:
        self._check_is_fitted()
        assert self._automaton is not None
        assert self._neg_class is not None
        assert self._pos_class is not None

        sequences = _validate_sequences(X, allow_empty=True)
        n_samples = len(sequences)
        y_pred = np.full(n_samples, -1, dtype=np.int64)
        rejected_mask = np.zeros(n_samples, dtype=np.bool_)

        for idx, seq in enumerate(sequences):
            state = self._automaton.initial_state
            rejected = False
            for sym in seq:
                next_state = state.transitions.get(sym)
                if next_state is None:
                    rejected = True
                    break
                state = next_state

            if rejected:
                rejected_mask[idx] = True
            else:
                y_pred[idx] = self._pos_class if state.is_accepting else self._neg_class

        return PredictionResult(y_pred=y_pred, rejected_mask=rejected_mask)

    def get_structural_metrics(self) -> StructuralMetrics:
        self._check_is_fitted()
        assert self._automaton is not None
        assert self._effective_alphabet_size is not None
        return compute_deterministic_automaton_metrics(
            self._automaton,
            alphabet_size=self._effective_alphabet_size,
        )


class RPNIMooreLearner(_BaseRPNILearner):
    """Passive Moore machine learner wrapping ``aalpy.learning_algs.run_RPNI(..., 'moore')``.

    Natively supports both binary and multiclass classification. Unrecognized
    transitions or non-class state outputs (e.g., ``None`` or ``"sink_state"``)
    are explicitly marked as rejected.
    """

    def __init__(
        self,
        alphabet_size: int | None = None,
        algorithm: RPNIAlgorithm = "gsm",
        input_completeness: InputCompleteness = None,
        random_seed: int = 42,
    ) -> None:
        super().__init__(
            alphabet_size=alphabet_size,
            algorithm=algorithm,
            input_completeness=input_completeness,
            random_seed=random_seed,
        )
        self._automaton: MooreMachine | None = None
        self._classes_set: set[int] = set()

    @property
    def name(self) -> str:
        return "rpni_moore"

    @property
    def supports_multiclass(self) -> bool:
        return True

    @property
    def automaton(self) -> MooreMachine:
        """Return the underlying fitted AALpy ``MooreMachine``."""
        self._check_is_fitted()
        assert self._automaton is not None
        return self._automaton

    def fit(self, X: Sequence[Sequence[str]], y: ArrayLike) -> Self:
        sequences = _validate_sequences(X, allow_empty=False)
        y_arr = _validate_targets(y)
        if len(sequences) != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same length, got {len(sequences)} and {y_arr.shape[0]}."
            )

        effective_alphabet_size = _resolve_alphabet_size(self.alphabet_size, sequences)
        classes = sorted(set(y_arr.tolist()))
        deduplicated, conflict_rate = _resolve_sequence_conflicts(sequences, y_arr)

        automaton = run_RPNI(
            deduplicated,
            automaton_type="moore",
            algorithm=self.algorithm,
            input_completeness=self.input_completeness,
            print_info=False,
        )
        if automaton is None:
            raise RuntimeError(
                "AALpy run_RPNI returned None despite deterministic deduplication."
            )

        self._automaton = automaton
        self._classes_set = set(classes)
        self._train_conflict_rate = conflict_rate
        self._effective_alphabet_size = effective_alphabet_size
        self._is_fitted = True
        return self

    def predict(self, X: Sequence[Sequence[str]]) -> PredictionResult:
        self._check_is_fitted()
        assert self._automaton is not None

        sequences = _validate_sequences(X, allow_empty=True)
        n_samples = len(sequences)
        y_pred = np.full(n_samples, -1, dtype=np.int64)
        rejected_mask = np.zeros(n_samples, dtype=np.bool_)

        for idx, seq in enumerate(sequences):
            state = self._automaton.initial_state
            rejected = False
            for sym in seq:
                next_state = state.transitions.get(sym)
                if next_state is None:
                    rejected = True
                    break
                state = next_state

            if rejected:
                rejected_mask[idx] = True
                continue

            out = state.output
            if (
                not isinstance(out, bool)
                and isinstance(out, (int, np.integer))
                and int(out) in self._classes_set
            ):
                y_pred[idx] = int(out)
            else:
                rejected_mask[idx] = True

        return PredictionResult(y_pred=y_pred, rejected_mask=rejected_mask)

    def get_structural_metrics(self) -> StructuralMetrics:
        self._check_is_fitted()
        assert self._automaton is not None
        assert self._effective_alphabet_size is not None
        return compute_deterministic_automaton_metrics(
            self._automaton,
            alphabet_size=self._effective_alphabet_size,
        )


def _logsumexp(values: Sequence[float]) -> float:
    """Compute ``log(sum(exp(v) for v in values))`` stably in log space."""
    max_val = max(values)
    if not math.isfinite(max_val):
        return max_val
    return max_val + math.log(sum(math.exp(v - max_val) for v in values))


def _markov_chain_log_likelihood(
    markov_chain: MarkovChain,
    sequence: tuple[str, ...],
) -> float:
    """Compute exact ``log P(sequence | markov_chain)`` in log space.

    Starts from ``markov_chain.initial_state`` (which emits the start sentinel)
    and propagates log-probabilities across outgoing transitions matching each
    symbol in ``sequence`` using log-sum-exp, avoiding floating-point underflow
    for both single-path and multi-path chains. Returns ``-math.inf`` if no
    strictly positive probability path exists.
    """
    current_log_dist: dict[Any, float] = {markov_chain.initial_state: 0.0}

    for sym in sequence:
        next_log_terms: dict[Any, list[float]] = defaultdict(list)
        for state, state_log_prob in current_log_dist.items():
            for next_state, trans_prob in state.transitions:
                if trans_prob > 0.0 and next_state.output == sym:
                    next_log_terms[next_state].append(
                        state_log_prob + math.log(float(trans_prob))
                    )

        if not next_log_terms:
            return -math.inf

        current_log_dist = {
            state: _logsumexp(terms) if len(terms) > 1 else terms[0]
            for state, terms in next_log_terms.items()
        }

    return _logsumexp(list(current_log_dist.values()))


class AlergiaLearner(BaseLearner):
    """One-MC-per-class generative classifier powered by ``aalpy.run_Alergia``.

    Fits one Markov Chain ``M_c`` per class using a shared start sentinel
    ``"__START__"``. Predicts ``argmax_c (log P(x | M_c) + log P(c))`` under MAP
    (or ``log P(x | M_c)`` when ``use_class_priors=False``). Sequences with zero
    likelihood under every class model are explicitly marked as rejected.
    """

    def __init__(
        self,
        alphabet_size: int | None = None,
        eps: float | Literal["auto"] = 0.05,
        use_class_priors: bool = True,
        random_seed: int = 42,
        start_symbol: str = DEFAULT_START_SYMBOL,
    ) -> None:
        super().__init__(alphabet_size=alphabet_size, random_seed=random_seed)
        if eps != "auto":
            if (
                isinstance(eps, bool)
                or not isinstance(eps, (int, float))
                or not math.isfinite(eps)
                or not (0.0 < float(eps) <= 2.0)
            ):
                raise ValueError(
                    f"eps must be a finite float in (0, 2] or 'auto', got {eps!r}."
                )
            eps = float(eps)
        if not isinstance(use_class_priors, bool):
            raise TypeError(
                f"use_class_priors must be a bool, got {type(use_class_priors).__name__}."
            )
        if not isinstance(start_symbol, str) or len(start_symbol) == 0:
            raise ValueError("start_symbol must be a non-empty string.")

        self.eps: float | Literal["auto"] = eps
        self.use_class_priors: bool = use_class_priors
        self.start_symbol: str = start_symbol

        self._models: dict[int, MarkovChain] = {}
        self._class_counts: dict[int, int] = {}
        self._log_priors: dict[int, float] = {}
        self._effective_alphabet_size: int | None = None

    @property
    def name(self) -> str:
        return "alergia"

    @property
    def input_representation(self) -> InputRepresentation:
        return "sequences"

    @property
    def supports_multiclass(self) -> bool:
        return True

    @property
    def models(self) -> dict[int, MarkovChain]:
        """Return a shallow copy of the per-class fitted Markov Chains."""
        self._check_is_fitted()
        return dict(self._models)

    def fit(self, X: Sequence[Sequence[str]], y: ArrayLike) -> Self:
        sequences = _validate_sequences(X, allow_empty=False)
        y_arr = _validate_targets(y)
        if len(sequences) != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same length, got {len(sequences)} and {y_arr.shape[0]}."
            )

        for seq in sequences:
            if self.start_symbol in seq:
                raise ValueError(
                    f"Input sequence contains reserved start_symbol {self.start_symbol!r}."
                )

        effective_alphabet_size = _resolve_alphabet_size(self.alphabet_size, sequences)
        classes = sorted(set(y_arr.tolist()))
        n_total = len(sequences)
        models: dict[int, MarkovChain] = {}
        class_counts: dict[int, int] = {}
        log_priors: dict[int, float] = {}

        for cls in classes:
            class_traces = [
                [self.start_symbol, *seq]
                for seq, label in zip(sequences, y_arr.tolist(), strict=True)
                if label == cls
            ]
            if self.eps == "auto":
                total_steps = sum(len(trace) - 1 for trace in class_traces)
                effective_eps: float = (
                    min(2.0, 10.0 / total_steps) if total_steps > 0 else 2.0
                )
            else:
                effective_eps = self.eps

            mc = run_Alergia(
                class_traces,
                automaton_type="mc",
                eps=effective_eps,
                print_info=False,
            )
            models[cls] = mc
            class_counts[cls] = len(class_traces)
            log_priors[cls] = math.log(len(class_traces) / n_total)

        self._models = models
        self._class_counts = class_counts
        self._log_priors = log_priors
        self._train_conflict_rate = 0.0
        self._effective_alphabet_size = effective_alphabet_size
        self._is_fitted = True
        return self

    def predict(self, X: Sequence[Sequence[str]]) -> PredictionResult:
        self._check_is_fitted()

        sequences = _validate_sequences(X, allow_empty=True)
        n_samples = len(sequences)
        y_pred = np.full(n_samples, -1, dtype=np.int64)
        rejected_mask = np.zeros(n_samples, dtype=np.bool_)

        ordered_classes = sorted(self._models.keys())

        for idx, seq in enumerate(sequences):
            scores: dict[int, float] = {}
            for cls in ordered_classes:
                ll = _markov_chain_log_likelihood(self._models[cls], seq)
                if math.isfinite(ll):
                    scores[cls] = (
                        ll + self._log_priors[cls] if self.use_class_priors else ll
                    )

            if not scores:
                rejected_mask[idx] = True
            else:
                # Deterministic tie-breaking: highest score, highest prior count, smallest class_id
                best_class = max(
                    scores.keys(),
                    key=lambda c: (scores[c], self._class_counts[c], -c),
                )
                y_pred[idx] = best_class

        return PredictionResult(y_pred=y_pred, rejected_mask=rejected_mask)

    def get_structural_metrics(self) -> StructuralMetrics:
        self._check_is_fitted()
        assert self._effective_alphabet_size is not None
        per_class = [
            compute_markov_chain_metrics(
                self._models[cls],
                alphabet_size=self._effective_alphabet_size,
            )
            for cls in sorted(self._models.keys())
        ]
        return aggregate_markov_chain_metrics(per_class)

    def get_hyperparams(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "random_seed": self.random_seed,
            "use_class_priors": self.use_class_priors,
        }


class DecisionTreeLearner(BaseLearner):
    """Unified wrapper around ``sklearn.tree.DecisionTreeClassifier``.

    Supports two explicit baseline modes:
        - ``mode="discretized"`` (``name="decision_tree_discretized"``): trained
          on ``encoder.discretize(X)`` for a fair comparison at equal binning.
        - ``mode="raw"`` (``name="decision_tree_raw"``): trained on original
          continuous numerical features as an upper-bound reference.
    """

    def __init__(
        self,
        mode: Literal["discretized", "raw"] = "discretized",
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        min_samples_split: int = 2,
        criterion: TreeCriterion = "gini",
        random_seed: int = 42,
    ) -> None:
        super().__init__(alphabet_size=None, random_seed=random_seed)
        if mode not in ("discretized", "raw"):
            raise ValueError(
                f"Invalid DecisionTreeLearner mode {mode!r}. Expected 'discretized' or 'raw'."
            )
        if criterion not in ("gini", "entropy", "log_loss"):
            raise ValueError(
                f"Invalid criterion {criterion!r}. Expected 'gini', 'entropy', or 'log_loss'."
            )

        self.mode: Literal["discretized", "raw"] = mode
        self.max_depth: int | None = max_depth
        self.min_samples_leaf: int = min_samples_leaf
        self.min_samples_split: int = min_samples_split
        self.criterion: TreeCriterion = criterion

        self._clf: DecisionTreeClassifier | None = None
        self._n_features_in: int | None = None

    @property
    def name(self) -> str:
        return (
            "decision_tree_discretized"
            if self.mode == "discretized"
            else "decision_tree_raw"
        )

    @property
    def input_representation(self) -> InputRepresentation:
        return self.mode

    @property
    def supports_multiclass(self) -> bool:
        return True

    @property
    def estimator(self) -> DecisionTreeClassifier:
        """Return the underlying fitted ``DecisionTreeClassifier``."""
        self._check_is_fitted()
        assert self._clf is not None
        return self._clf

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        X_arr = _validate_feature_matrix(X, allow_empty=False)
        y_arr = _validate_targets(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same length, got {X_arr.shape[0]} and {y_arr.shape[0]}."
            )

        clf = DecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_seed,
        )
        clf.fit(X_arr, y_arr)

        self._clf = clf
        self._n_features_in = int(X_arr.shape[1])
        self._train_conflict_rate = 0.0
        self._is_fitted = True
        return self

    def predict(self, X: ArrayLike) -> PredictionResult:
        self._check_is_fitted()
        assert self._clf is not None
        assert self._n_features_in is not None

        X_arr = _validate_feature_matrix(X, allow_empty=True)
        if X_arr.shape[1] != self._n_features_in:
            raise ValueError(
                f"Expected {self._n_features_in} features, got {X_arr.shape[1]}."
            )
        if X_arr.shape[0] == 0:
            return PredictionResult(
                y_pred=np.empty(0, dtype=np.int64),
                rejected_mask=np.empty(0, dtype=np.bool_),
            )

        preds = np.asarray(self._clf.predict(X_arr), dtype=np.int64)
        rejected_mask = np.zeros(preds.shape[0], dtype=np.bool_)
        return PredictionResult(y_pred=preds, rejected_mask=rejected_mask)

    def get_structural_metrics(self) -> StructuralMetrics:
        self._check_is_fitted()
        assert self._clf is not None
        return compute_decision_tree_metrics(self._clf)

    def get_hyperparams(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "min_samples_split": self.min_samples_split,
            "random_seed": self.random_seed,
        }


def create_learner(name: str, **kwargs: Any) -> BaseLearner:
    """Instantiate a learner by canonical name.

    Supported names: ``'rpni_dfa'``, ``'rpni_moore'``, ``'alergia'``,
    ``'decision_tree_discretized'``, ``'decision_tree_raw'``.
    """
    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized == "rpni_dfa":
        return RPNIDFALearner(**kwargs)
    if normalized == "rpni_moore":
        return RPNIMooreLearner(**kwargs)
    if normalized == "alergia":
        return AlergiaLearner(**kwargs)
    if normalized == "decision_tree_discretized":
        return DecisionTreeLearner(mode="discretized", **kwargs)
    if normalized == "decision_tree_raw":
        return DecisionTreeLearner(mode="raw", **kwargs)
    raise ValueError(
        f"Unsupported learner {name!r}. Supported learners: "
        "'rpni_dfa', 'rpni_moore', 'alergia', "
        "'decision_tree_discretized', 'decision_tree_raw'."
    )
