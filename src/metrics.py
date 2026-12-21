"""Performance and structural metrics for passive automata and tree baselines.

This module implements pure, deterministic metric calculations with explicit
tracking of unrecognized/rejected test strings under two parallel fallback
policies (``majority_fallback`` and ``reject_as_wrong``) alongside selective
metrics on accepted samples and structural complexity metrics.
"""

from __future__ import annotations

from collections import deque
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
    """

    n_states: int
    n_transitions: int
    max_depth: int
    transition_density: float | None
    is_input_complete: bool | None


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


def _validate_alphabet_size(alphabet_size: int) -> int:
    """Validate that the theoretical alphabet size is a positive integer."""
    if (
        isinstance(alphabet_size, bool)
        or not isinstance(alphabet_size, (int, np.integer))
        or int(alphabet_size) < 1
    ):
        raise ValueError(
            f"alphabet_size must be a positive integer, got {alphabet_size!r}."
        )
    return int(alphabet_size)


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
) -> StructuralMetrics:
    """Compute structural metrics for a deterministic AALpy automaton (DFA or Moore).

    Args:
        automaton: Fitted AALpy ``Dfa`` or ``MooreMachine`` (or compatible object
            exposing ``states``, ``initial_state``, and ``state.transitions``).
        alphabet_size: Theoretical encoder alphabet size ``|Sigma|`` (e.g. 2 for
            Binary/Gray, ``n_bins`` for Symbolic).

    Returns:
        ``StructuralMetrics`` with ``transition_density = |T| / (|S| * |Sigma|)``.
    """
    sigma = _validate_alphabet_size(alphabet_size)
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

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=transition_density,
        is_input_complete=is_input_complete,
    )


def compute_markov_chain_metrics(
    markov_chain: Any,
    alphabet_size: int,
) -> StructuralMetrics:
    """Compute structural metrics for a single AALpy ``MarkovChain``.

    Only transitions with strictly positive probability ``p > 0`` are counted.
    ``transition_density`` uses the theoretical encoder alphabet size ``|Sigma|``.
    """
    sigma = _validate_alphabet_size(alphabet_size)
    states = list(markov_chain.states)
    n_states = len(states)

    if n_states == 0:
        return StructuralMetrics(
            n_states=0,
            n_transitions=0,
            max_depth=0,
            transition_density=0.0,
            is_input_complete=False,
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

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=transition_density,
        is_input_complete=is_input_complete,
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
    """
    if len(per_class_metrics) == 0:
        raise ValueError("per_class_metrics must contain at least one element.")

    densities = [
        m.transition_density
        for m in per_class_metrics
        if m.transition_density is not None
    ]
    mean_density = float(np.mean(densities)) if densities else None

    return StructuralMetrics(
        n_states=sum(m.n_states for m in per_class_metrics),
        n_transitions=sum(m.n_transitions for m in per_class_metrics),
        max_depth=max(m.max_depth for m in per_class_metrics),
        transition_density=mean_density,
        is_input_complete=all(bool(m.is_input_complete) for m in per_class_metrics),
    )


def compute_decision_tree_metrics(clf: DecisionTreeClassifier) -> StructuralMetrics:
    """Compute structural metrics for a fitted ``DecisionTreeClassifier``.

    ``transition_density`` is ``None`` because numerical tree splits do not
    operate over a finite symbolic alphabet comparable to automata.
    """
    check_is_fitted(clf, attributes=["tree_"])

    n_states = int(clf.tree_.node_count)
    n_transitions = max(0, n_states - 1)
    max_depth = int(clf.get_depth())

    return StructuralMetrics(
        n_states=n_states,
        n_transitions=n_transitions,
        max_depth=max_depth,
        transition_density=None,
        is_input_complete=True,
    )
