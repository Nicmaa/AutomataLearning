"""Performance and structural metrics for passive automata and tree baselines.

This module implements pure, deterministic metric calculations with explicit
tracking of unrecognized/rejected test strings under two parallel fallback
policies (``majority_fallback`` and ``reject_as_wrong``) alongside selective
metrics on accepted samples and structural complexity metrics.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class PredictionResult:
    """Uniform prediction output with explicit rejection tracking.

    Attributes:
        y_pred: 1D ``int64`` array of predicted class labels; entries where
            ``rejected_mask`` is ``True`` hold the sentinel value ``-1``.
        rejected_mask: 1D boolean array where ``True`` indicates that the
            corresponding input sequence could not be classified by the model.
    """

    y_pred: np.ndarray
    rejected_mask: np.ndarray

    def __post_init__(self) -> None:
        y_pred_arr = np.asarray(self.y_pred, dtype=np.int64)
        rejected_arr = np.asarray(self.rejected_mask, dtype=np.bool_)

        if y_pred_arr.ndim != 1:
            raise ValueError(
                f"y_pred must be a 1D array, got shape {y_pred_arr.shape}."
            )
        if rejected_arr.ndim != 1:
            raise ValueError(
                f"rejected_mask must be a 1D array, got shape {rejected_arr.shape}."
            )
        if y_pred_arr.shape[0] != rejected_arr.shape[0]:
            raise ValueError(
                "y_pred and rejected_mask must have the same length, "
                f"got {y_pred_arr.shape[0]} and {rejected_arr.shape[0]}."
            )

        object.__setattr__(self, "y_pred", y_pred_arr)
        object.__setattr__(self, "rejected_mask", rejected_arr)


@dataclass(frozen=True)
class StructuralMetrics:
    """Uniform structural complexity metrics for automata and tree baselines.

    Attributes:
        n_states: Number of states (automata) or total nodes (DecisionTree).
        n_transitions: Number of defined/positive-probability transitions
            (automata) or tree edges ``node_count - 1`` (DecisionTree).
        max_depth: Maximum shortest-path BFS distance from the initial state
            across all reachable states (coincides with ``get_depth()`` on trees
            and remains well-defined on cyclic automata).
        transition_density: ``|T| / (|S| * |Sigma|)`` using the theoretical
            encoder alphabet size ``|Sigma|`` (averaged across class MCs for
            Alergia), or ``None`` for DecisionTree.
        is_input_complete: Whether every state defines transitions for all
            ``|Sigma|`` symbols (``True`` for DecisionTree).
        description_length: Model description length in bits using
            ``max(arg, 1)`` inside every ``log2``, or ``None`` when undefined
            (e.g., ``decision_tree_raw``).
    """

    n_states: int
    n_transitions: int
    max_depth: int
    transition_density: float | None
    is_input_complete: bool | None
    description_length: float | None = None


@dataclass(frozen=True)
class PerformanceMetrics:
    """Test-set performance metrics under both rejection fallback policies.

    Policy summary:
        - ``majority_fallback``: rejected strings are assigned ``majority_class``
          learned strictly from ``y_train``.
        - ``reject_as_wrong``: rejected strings always count as errors; for
          ``f1_macro_reject_as_wrong`` they receive a sentinel label outside the
          known class set so each rejection counts as a False Negative for its
          true class without adding False Positives to any other class.
        - ``accepted_*``: selective metrics computed exclusively on accepted
          strings (``float("nan")`` when ``n_accepted == 0``).
    """

    n_samples: int
    n_accepted: int
    n_rejected: int
    rejection_rate: float
    accuracy_majority_fallback: float
    f1_macro_majority_fallback: float
    accuracy_reject_as_wrong: float
    f1_macro_reject_as_wrong: float
    accepted_accuracy: float
    accepted_f1_macro: float


@dataclass(frozen=True)
class TrainPerformanceMetrics:
    """Training-set metrics used to quantify overfitting and generalization gap."""

    n_train_samples: int
    train_conflict_rate: float
    train_accuracy: float
    train_f1_macro: float
    train_rejection_rate: float


def _validate_int_targets(y: ArrayLike, *, allow_empty: bool = False) -> np.ndarray:
    """Convert target array to validated 1D int64 NumPy array."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D target array, got shape {arr.shape}.")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError("Target array must contain at least one sample.")
    if arr.size > 0 and (
        arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(
            f"Target labels must be integers (not bool/float), got dtype {arr.dtype}."
        )
    return arr.astype(np.int64, copy=False)


def compute_majority_class(y_train: ArrayLike) -> int:
    """Return the majority class label from ``y_train`` with deterministic tie-breaking.

    Ties are broken in favor of the smallest integer ``class_id``.
    """
    y_arr = _validate_int_targets(y_train, allow_empty=False)
    unique_classes, counts = np.unique(y_arr, return_counts=True)
    # np.unique returns sorted classes; np.argmax picks the first max (smallest id).
    best_idx = int(np.argmax(counts))
    return int(unique_classes[best_idx])


def compute_conflict_rate(
    encoded_X: Sequence[Any] | np.ndarray,
    y: ArrayLike,
) -> float:
    """Compute the fraction of samples involved in label collisions after encoding.

    A sample is counted as conflicting if its discrete representation in
    ``encoded_X`` appears with at least two distinct labels in ``y``. Accepts
    both sequence encodings (e.g., ``list[tuple[str, ...]]`` or ``list[str]``)
    and 2D integer bin matrices (``np.ndarray`` from ``encoder.discretize``).

    Args:
        encoded_X: Encoded representations of shape/length ``n_samples``.
        y: 1D integer target labels of length ``n_samples``.

    Returns:
        Conflict rate in ``[0.0, 1.0]`` (``0.0`` for empty inputs).
    """
    if isinstance(encoded_X, (str, bytes)):
        raise TypeError(
            "encoded_X must be a sequence of encoded samples or 2D array, not str/bytes."
        )

    y_arr = _validate_int_targets(y, allow_empty=True)

    keys: list[Any]
    if isinstance(encoded_X, np.ndarray):
        if encoded_X.ndim != 2:
            raise ValueError(
                f"2D array expected for ndarray encoded_X, got shape {encoded_X.shape}."
            )
        keys = [tuple(row.tolist()) for row in encoded_X]
    else:
        keys = []
        for item in encoded_X:
            if isinstance(item, np.ndarray):
                keys.append(tuple(item.tolist()))
            elif isinstance(item, (str, bytes)):
                keys.append(item)
            else:
                keys.append(tuple(item))

    if len(keys) != y_arr.shape[0]:
        raise ValueError(
            "encoded_X and y must have the same length, "
            f"got {len(keys)} and {y_arr.shape[0]}."
        )
    if len(keys) == 0:
        return 0.0

    grouped: dict[Any, list[int]] = defaultdict(list)
    for key, label in zip(keys, y_arr.tolist(), strict=True):
        grouped[key].append(int(label))

    conflicting_samples = sum(
        len(labels) for labels in grouped.values() if len(set(labels)) >= 2
    )
    return float(conflicting_samples / len(keys))


def _resolve_class_list(
    y_true: np.ndarray,
    majority_class: int,
    classes: Sequence[int] | None,
    y_pred_accepted: np.ndarray | None = None,
) -> list[int]:
    """Return sorted unique integer class labels for macro-averaged metrics."""
    if classes is not None:
        if len(classes) == 0:
            raise ValueError("classes must not be empty when provided.")
        class_list = sorted({int(c) for c in classes})
        return class_list
    observed = set(y_true.tolist())
    observed.add(int(majority_class))
    if y_pred_accepted is not None:
        observed.update(y_pred_accepted.tolist())
    return sorted(observed)


def evaluate_predictions(
    y_true: ArrayLike,
    prediction: PredictionResult,
    majority_class: int,
    classes: Sequence[int] | None = None,
) -> PerformanceMetrics:
    """Compute test performance metrics under both rejection fallback policies.

    Args:
        y_true: Ground-truth integer class labels of shape ``(n_samples,)``.
        prediction: ``PredictionResult`` returned by a ``BaseLearner``.
        majority_class: Majority class computed strictly on ``y_train`` for
            ``majority_fallback``.
        classes: Optional full ordered set of dataset class IDs for macro F1.

    Returns:
        ``PerformanceMetrics`` containing both fallback policies, explicit
        ``rejection_rate``, and selective metrics on accepted samples.
    """
    if isinstance(majority_class, bool) or not isinstance(
        majority_class, (int, np.integer)
    ):
        raise TypeError(
            f"majority_class must be an integer, got {type(majority_class).__name__}."
        )
    majority_cls = int(majority_class)

    y_true_arr = _validate_int_targets(y_true, allow_empty=True)
    if y_true_arr.shape[0] != prediction.y_pred.shape[0]:
        raise ValueError(
            "y_true and prediction must have the same length, "
            f"got {y_true_arr.shape[0]} and {prediction.y_pred.shape[0]}."
        )

    n_samples = int(y_true_arr.shape[0])
    if n_samples == 0:
        return PerformanceMetrics(
            n_samples=0,
            n_accepted=0,
            n_rejected=0,
            rejection_rate=0.0,
            accuracy_majority_fallback=float("nan"),
            f1_macro_majority_fallback=float("nan"),
            accuracy_reject_as_wrong=float("nan"),
            f1_macro_reject_as_wrong=float("nan"),
            accepted_accuracy=float("nan"),
            accepted_f1_macro=float("nan"),
        )

    rejected = prediction.rejected_mask
    accepted = ~rejected
    class_list = _resolve_class_list(
        y_true_arr,
        majority_cls,
        classes,
        y_pred_accepted=prediction.y_pred[accepted],
    )

    n_rejected = int(np.sum(rejected))
    n_accepted = n_samples - n_rejected
    rejection_rate = float(n_rejected / n_samples)

    # Policy 1: Majority-class fallback
    y_pred_majority = np.where(rejected, majority_cls, prediction.y_pred)
    acc_majority = float(accuracy_score(y_true_arr, y_pred_majority))
    f1_majority = float(
        f1_score(
            y_true_arr,
            y_pred_majority,
            labels=class_list,
            average="macro",
            zero_division=0,
        )
    )

    # Policy 2: Reject-as-wrong (sentinel outside known classes -> FN for true class)
    sentinel = -1 if -1 not in class_list else min(class_list) - 1
    y_pred_wrong = np.where(rejected, sentinel, prediction.y_pred)
    acc_wrong = float(np.mean(accepted & (prediction.y_pred == y_true_arr)))
    f1_wrong = float(
        f1_score(
            y_true_arr,
            y_pred_wrong,
            labels=class_list,
            average="macro",
            zero_division=0,
        )
    )

    # Selective metrics on accepted samples only
    if n_accepted == 0:
        accepted_acc = float("nan")
        accepted_f1 = float("nan")
    else:
        y_true_acc = y_true_arr[accepted]
        y_pred_acc = prediction.y_pred[accepted]
        accepted_acc = float(accuracy_score(y_true_acc, y_pred_acc))
        # Use classes present in the accepted subset (union of true and predicted)
        # so classes that were 100% rejected do not inject artificial zeros into
        # selective accepted F1.
        accepted_f1 = float(
            f1_score(
                y_true_acc,
                y_pred_acc,
                average="macro",
                zero_division=0,
            )
        )

    return PerformanceMetrics(
        n_samples=n_samples,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
        rejection_rate=rejection_rate,
        accuracy_majority_fallback=acc_majority,
        f1_macro_majority_fallback=f1_majority,
        accuracy_reject_as_wrong=acc_wrong,
        f1_macro_reject_as_wrong=f1_wrong,
        accepted_accuracy=accepted_acc,
        accepted_f1_macro=accepted_f1,
    )


def evaluate_train_predictions(
    y_train: ArrayLike,
    prediction: PredictionResult,
    majority_class: int,
    train_conflict_rate: float = 0.0,
    classes: Sequence[int] | None = None,
) -> TrainPerformanceMetrics:
    """Compute training-set performance metrics to measure overfitting.

    Uses the ``majority_fallback`` policy for ``train_accuracy`` and
    ``train_f1_macro``, matching ``DESIGN.md`` Section 3.2.
    """
    perf = evaluate_predictions(
        y_true=y_train,
        prediction=prediction,
        majority_class=majority_class,
        classes=classes,
    )
    return TrainPerformanceMetrics(
        n_train_samples=perf.n_samples,
        train_conflict_rate=float(train_conflict_rate),
        train_accuracy=perf.accuracy_majority_fallback,
        train_f1_macro=perf.f1_macro_majority_fallback,
        train_rejection_rate=perf.rejection_rate,
    )


def _log2_pos(value: float) -> float:
    """Compute ``log2(max(value, 1))`` safely without domain errors."""
    return math.log2(max(value, 1))


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a metric parameter is a positive non-boolean integer."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    """Validate that a metric parameter is a non-negative non-boolean integer."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return int(value)


def _validate_alphabet_size(alphabet_size: int) -> int:
    """Validate that the theoretical alphabet size is a positive integer."""
    return _validate_positive_int(alphabet_size, "alphabet_size")


def _bfs_max_depth(
    initial_state: Any,
    get_neighbors: Callable[[Any], Iterable[Any]],
) -> int:
    """Compute maximum shortest-path BFS distance from ``initial_state``.

    Safe on cyclic graphs and disconnected automata; returns 0 when
    ``initial_state`` is ``None`` or has no outgoing edges to other states.
    """
    if initial_state is None:
        return 0

    visited: set[Any] = {initial_state}
    queue: deque[tuple[Any, int]] = deque([(initial_state, 0)])
    max_depth = 0

    while queue:
        state, depth = queue.popleft()
        max_depth = max(max_depth, depth)
        for neighbor in get_neighbors(state):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return max_depth


def compute_deterministic_automaton_metrics(
    automaton: Any,
    alphabet_size: int,
    n_classes: int | None = None,
) -> StructuralMetrics:
    """Compute structural metrics for a deterministic AALpy automaton (DFA or Moore).

    Args:
        automaton: Fitted AALpy ``Dfa`` or ``MooreMachine`` (or compatible object
            exposing ``states``, ``initial_state``, and ``state.transitions``).
        alphabet_size: Theoretical encoder alphabet size ``|Sigma|`` (e.g. 2 for
            Binary/Gray, ``n_bins`` for Symbolic).
        n_classes: Number of classification classes ``K`` used for bit-level
            description length ``|T| * (log2(|S|) + log2(|Sigma|)) + |S| * log2(K)``.
            When ``None``, ``description_length`` is ``None``.

    Returns:
        ``StructuralMetrics`` with ``transition_density = |T| / (|S| * |Sigma|)``
        and ``description_length`` in bits.
    """
    sigma = _validate_alphabet_size(alphabet_size)
    validated_classes = (
        _validate_positive_int(n_classes, "n_classes")
        if n_classes is not None
        else None
    )
    states = list(automaton.states)
    n_states = len(states)
    n_transitions = sum(len(state.transitions) for state in states)

    if n_states == 0:
        return StructuralMetrics(
            n_states=0,
            n_transitions=0,
            max_depth=0,
            transition_density=0.0,
            is_input_complete=False,
            description_length=0.0 if validated_classes is not None else None,
        )

    observed_symbols = {sym for state in states for sym in state.transitions}
    if len(observed_symbols) > sigma:
        raise ValueError(
            f"alphabet_size ({sigma}) is smaller than the automaton's observed "
            f"alphabet ({len(observed_symbols)})."
        )

    max_depth = _bfs_max_depth(
        automaton.initial_state,
        lambda state: state.transitions.values(),
    )
    transition_density = float(n_transitions / (n_states * sigma))
    is_input_complete = all(len(state.transitions) >= sigma for state in states)
    description_length = (
        float(
            n_transitions * (_log2_pos(n_states) + _log2_pos(sigma))
            + n_states * _log2_pos(validated_classes)
        )
        if validated_classes is not None
        else None
    )

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=transition_density,
        is_input_complete=is_input_complete,
        description_length=description_length,
    )


def compute_markov_chain_metrics(
    markov_chain: Any,
    alphabet_size: int,
    n_samples: int | None = None,
) -> StructuralMetrics:
    """Compute structural metrics for a single AALpy ``MarkovChain``.

    Only transitions with strictly positive probability ``p > 0`` are counted.
    ``transition_density`` uses the theoretical encoder alphabet size ``|Sigma|``.
    When ``n_samples`` (``N_c``) is provided, computes description length in bits:
    ``|S_c| * log2(|Sigma|) + |T_c| * (log2(|S_c|) + 0.5 * log2(N_c))``.
    """
    sigma = _validate_alphabet_size(alphabet_size)
    validated_samples = (
        _validate_non_negative_int(n_samples, "n_samples")
        if n_samples is not None
        else None
    )
    states = list(markov_chain.states)
    n_states = len(states)

    if n_states == 0:
        return StructuralMetrics(
            n_states=0,
            n_transitions=0,
            max_depth=0,
            transition_density=0.0,
            is_input_complete=False,
            description_length=0.0 if validated_samples is not None else None,
        )

    observed_outputs = {
        next_state.output
        for state in states
        for next_state, prob in state.transitions
        if prob > 0.0
    }
    if len(observed_outputs) > sigma:
        raise ValueError(
            f"alphabet_size ({sigma}) is smaller than the Markov chain's observed "
            f"transition output alphabet ({len(observed_outputs)})."
        )

    n_transitions = sum(
        sum(1 for _, prob in state.transitions if prob > 0.0) for state in states
    )
    max_depth = _bfs_max_depth(
        markov_chain.initial_state,
        lambda state: (
            next_state for next_state, prob in state.transitions if prob > 0.0
        ),
    )
    transition_density = float(n_transitions / (n_states * sigma))
    is_input_complete = all(
        len({next_state.output for next_state, prob in state.transitions if prob > 0.0})
        >= sigma
        for state in states
    )
    description_length = (
        float(
            n_states * _log2_pos(sigma)
            + n_transitions * (_log2_pos(n_states) + 0.5 * _log2_pos(validated_samples))
        )
        if validated_samples is not None
        else None
    )

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=transition_density,
        is_input_complete=is_input_complete,
        description_length=description_length,
    )


def aggregate_markov_chain_metrics(
    per_class_metrics: Sequence[StructuralMetrics],
) -> StructuralMetrics:
    """Aggregate per-class Markov Chain metrics for ``AlergiaLearner``.

    Aggregation follows ``DESIGN.md`` Section 3.3:
        - ``n_states``: sum across classes
        - ``n_transitions``: sum across classes
        - ``max_depth``: max across classes
        - ``transition_density``: arithmetic mean across classes
        - ``is_input_complete``: logical AND across classes
        - ``description_length``: sum across classes (when all classes provide it)
    """
    if len(per_class_metrics) == 0:
        raise ValueError("per_class_metrics must contain at least one element.")

    densities = [
        m.transition_density
        for m in per_class_metrics
        if m.transition_density is not None
    ]
    mean_density = float(np.mean(densities)) if densities else None

    if all(m.description_length is not None for m in per_class_metrics):
        total_dl: float | None = float(
            sum(m.description_length for m in per_class_metrics if m.description_length is not None)
        )
    else:
        total_dl = None

    return StructuralMetrics(
        n_states=sum(m.n_states for m in per_class_metrics),
        n_transitions=sum(m.n_transitions for m in per_class_metrics),
        max_depth=max(m.max_depth for m in per_class_metrics),
        transition_density=mean_density,
        is_input_complete=all(bool(m.is_input_complete) for m in per_class_metrics),
        description_length=total_dl,
    )


def compute_decision_tree_metrics(
    clf: DecisionTreeClassifier,
    n_bins: int | None = None,
) -> StructuralMetrics:
    """Compute structural metrics for a fitted ``DecisionTreeClassifier``.

    ``transition_density`` is ``None`` because numerical tree splits do not
    operate over a finite symbolic alphabet comparable to automata.
    When ``n_bins`` (``L``) is provided (for ``decision_tree_discretized``),
    computes description length in bits:
    ``n_nodes + n_internal * (log2(d) + log2(max(L - 1, 1))) + n_leaves * log2(K)``.
    When ``n_bins`` is ``None`` (``decision_tree_raw``), ``description_length``
    is ``None``.
    """
    check_is_fitted(clf, attributes=["tree_"])

    n_states = int(clf.tree_.node_count)
    n_transitions = max(0, n_states - 1)
    max_depth = int(clf.get_depth())

    description_length: float | None = None
    if n_bins is not None:
        validated_bins = _validate_positive_int(n_bins, "n_bins")
        n_leaves = int(clf.get_n_leaves())
        n_internal = n_states - n_leaves
        n_features = int(clf.n_features_in_)
        n_classes = int(clf.n_classes_)
        description_length = float(
            n_states
            + n_internal
            * (_log2_pos(n_features) + _log2_pos(validated_bins - 1))
            + n_leaves * _log2_pos(n_classes)
        )

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=None,
        is_input_complete=True,
        description_length=description_length,
    )
