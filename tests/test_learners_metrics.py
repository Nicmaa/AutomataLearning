"""Unit tests for ``src/metrics.py`` and ``src/learners.py``."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from src.encoders import GrayCodeEncoder, SymbolicEncoder
from src.learners import (
    AlergiaLearner,
    BaseLearner,
    DecisionTreeLearner,
    RPNIDFALearner,
    RPNIMooreLearner,
    _markov_chain_log_likelihood,
    create_learner,
)
from src.metrics import (
    PredictionResult,
    aggregate_markov_chain_metrics,
    compute_conflict_rate,
    compute_decision_tree_metrics,
    compute_deterministic_automaton_metrics,
    compute_majority_class,
    compute_markov_chain_metrics,
    evaluate_predictions,
    evaluate_train_predictions,
)


@dataclass(eq=False)
class _DummyDetState:
    state_id: str
    transitions: dict[str, _DummyDetState] = field(default_factory=dict)


@dataclass
class _DummyDetAutomaton:
    initial_state: _DummyDetState
    states: list[_DummyDetState]


@dataclass(eq=False)
class _DummyMcState:
    state_id: str
    output: str
    transitions: list[tuple[_DummyMcState, float]] = field(default_factory=list)


@dataclass
class _DummyMarkovChain:
    initial_state: _DummyMcState
    states: list[_DummyMcState]


class TestPerformanceMetrics:
    """Verify exact mathematical outputs and edge cases of performance metrics."""

    def test_compute_majority_class_and_deterministic_tie_break(self) -> None:
        assert compute_majority_class([2, 1, 2, 0, 2]) == 2
        # Tie between class 1 and class 3 -> smallest class_id wins
        assert compute_majority_class([3, 1, 3, 1]) == 1

    def test_compute_conflict_rate_sequences_strings_and_arrays(self) -> None:
        # Sequences with collisions: ("0","0") has 3 colliding samples, ("1","1") has 2 -> 5/7
        seqs = [
            ("0", "0"),
            ("0", "0"),
            ("0", "0"),
            ("1", "1"),
            ("1", "1"),
            ("0", "1"),
            ("1", "0"),
        ]
        y = np.array([1, 1, 0, 0, 1, 0, 1], dtype=np.int64)
        assert compute_conflict_rate(seqs, y) == pytest.approx(5.0 / 7.0)

        # String encodings
        assert compute_conflict_rate(["00", "00", "11", "11"], [0, 1, 1, 1]) == pytest.approx(
            0.5
        )

        # 2D discretized integer bin matrix (as passed to decision_tree_discretized)
        X_disc = np.array([[0, 0], [0, 0], [1, 1], [2, 1]], dtype=np.int64)
        assert compute_conflict_rate(X_disc, [0, 1, 1, 0]) == pytest.approx(0.5)

        # No conflicts & empty input
        assert compute_conflict_rate(X_disc, [0, 0, 1, 1]) == pytest.approx(0.0)
        assert compute_conflict_rate([], []) == pytest.approx(0.0)
        assert compute_conflict_rate(np.empty((0, 2), dtype=np.int64), []) == pytest.approx(
            0.0
        )

        # Validation errors
        with pytest.raises(TypeError, match="not str/bytes"):
            compute_conflict_rate("0101", [0, 1, 0, 1])
        with pytest.raises(ValueError, match="same length"):
            compute_conflict_rate([("0",), ("1",)], [0])
        with pytest.raises(ValueError, match="2D array"):
            compute_conflict_rate(np.array([0, 1]), [0, 1])

    def test_zero_rejections_all_policies_agree(self) -> None:
        y_true = np.array([0, 0, 1, 1], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([0, 1, 1, 1], dtype=np.int64),
            rejected_mask=np.array([False, False, False, False]),
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            prediction=pred,
            majority_class=0,
            classes=[0, 1],
        )
        assert metrics.n_samples == 4
        assert metrics.n_accepted == 4
        assert metrics.n_rejected == 0
        assert metrics.rejection_rate == pytest.approx(0.0)
        assert metrics.accuracy_majority_fallback == pytest.approx(0.75)
        assert metrics.accuracy_reject_as_wrong == pytest.approx(0.75)
        assert metrics.accepted_accuracy == pytest.approx(0.75)
        # Class 0: TP=1, FP=0, FN=1 -> F1 = 2/3; Class 1: TP=2, FP=1, FN=0 -> F1 = 4/5
        expected_f1 = (2.0 / 3.0 + 4.0 / 5.0) / 2.0
        assert metrics.f1_macro_majority_fallback == pytest.approx(expected_f1)
        assert metrics.f1_macro_reject_as_wrong == pytest.approx(expected_f1)
        assert metrics.accepted_f1_macro == pytest.approx(expected_f1)

    def test_partial_rejections_exact_dual_policies(self) -> None:
        # y_true = [0, 0, 1, 1], accepted predictions on indices 0 and 2 are exact,
        # indices 1 (true=0) and 3 (true=1) are rejected, majority_class = 0.
        y_true = np.array([0, 0, 1, 1], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([0, -1, 1, -1], dtype=np.int64),
            rejected_mask=np.array([False, True, False, True]),
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            prediction=pred,
            majority_class=0,
            classes=[0, 1],
        )

        assert metrics.n_samples == 4
        assert metrics.n_accepted == 2
        assert metrics.n_rejected == 2
        assert metrics.rejection_rate == pytest.approx(0.5)

        # Majority fallback: y_pred_maj = [0, 0, 1, 0]
        # Accuracy = 3/4 = 0.75
        # Class 0: TP=2, FP=1, FN=0 -> F1 = 4/5 = 0.8
        # Class 1: TP=1, FP=0, FN=1 -> F1 = 2/3
        assert metrics.accuracy_majority_fallback == pytest.approx(0.75)
        assert metrics.f1_macro_majority_fallback == pytest.approx(
            (0.8 + 2.0 / 3.0) / 2.0
        )

        # Reject as wrong: y_pred_wrong = [0, -1, 1, -1]
        # Accuracy = 2/4 = 0.5
        # Class 0: TP=1, FP=0, FN=1 -> F1 = 2/3
        # Class 1: TP=1, FP=0, FN=1 -> F1 = 2/3
        assert metrics.accuracy_reject_as_wrong == pytest.approx(0.5)
        assert metrics.f1_macro_reject_as_wrong == pytest.approx(2.0 / 3.0)

        # Selective accepted metrics on [0, 1] vs [0, 1] -> perfect 1.0
        assert metrics.accepted_accuracy == pytest.approx(1.0)
        assert metrics.accepted_f1_macro == pytest.approx(1.0)

    def test_all_rejected_returns_nan_for_accepted_metrics(self) -> None:
        y_true = np.array([0, 0, 1, 2], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([-1, -1, -1, -1], dtype=np.int64),
            rejected_mask=np.array([True, True, True, True]),
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            prediction=pred,
            majority_class=0,
            classes=[0, 1, 2],
        )

        assert metrics.n_accepted == 0
        assert metrics.n_rejected == 4
        assert metrics.rejection_rate == pytest.approx(1.0)
        assert metrics.accuracy_majority_fallback == pytest.approx(0.5)
        # Class 0: TP=2, FP=2, FN=0 -> F1=2/3; Class 1 & 2: F1=0 -> macro = 2/9
        assert metrics.f1_macro_majority_fallback == pytest.approx(2.0 / 9.0)
        assert metrics.accuracy_reject_as_wrong == pytest.approx(0.0)
        assert metrics.f1_macro_reject_as_wrong == pytest.approx(0.0)
        assert math.isnan(metrics.accepted_accuracy)
        assert math.isnan(metrics.accepted_f1_macro)

    def test_empty_test_set_returns_zero_rejection_and_nans(self) -> None:
        pred = PredictionResult(
            y_pred=np.empty(0, dtype=np.int64),
            rejected_mask=np.empty(0, dtype=np.bool_),
        )
        metrics = evaluate_predictions(
            y_true=np.empty(0, dtype=np.int64),
            prediction=pred,
            majority_class=0,
            classes=[0, 1],
        )
        assert metrics.n_samples == 0
        assert metrics.rejection_rate == pytest.approx(0.0)
        assert math.isnan(metrics.accuracy_majority_fallback)
        assert math.isnan(metrics.accepted_accuracy)

    def test_evaluate_train_predictions(self) -> None:
        y_train = np.array([0, 0, 1, 1], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([0, 0, 1, -1], dtype=np.int64),
            rejected_mask=np.array([False, False, False, True]),
        )
        train_metrics = evaluate_train_predictions(
            y_train=y_train,
            prediction=pred,
            majority_class=0,
            train_conflict_rate=0.25,
            classes=[0, 1],
        )
        assert train_metrics.n_train_samples == 4
        assert train_metrics.train_conflict_rate == pytest.approx(0.25)
        assert train_metrics.train_rejection_rate == pytest.approx(0.25)
        assert train_metrics.train_accuracy == pytest.approx(0.75)
        assert train_metrics.train_f1_macro == pytest.approx((0.8 + 2.0 / 3.0) / 2.0)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            PredictionResult(
                y_pred=np.array([0, 1]),
                rejected_mask=np.array([False]),
            )
        with pytest.raises(TypeError):
            evaluate_predictions(
                y_true=np.array([0, 1]),
                prediction=PredictionResult(np.array([0, 1]), np.array([False, False])),
                majority_class=True,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            evaluate_predictions(
                y_true=np.array([0, 1, 0]),
                prediction=PredictionResult(np.array([0, 1]), np.array([False, False])),
                majority_class=0,
            )

    def test_negative_class_label_minus_one_uses_disjoint_sentinel(self) -> None:
        # Dataset uses class labels {-1, 1}; sentinel must shift to -2 so
        # rejected samples never collide with real class -1.
        y_true = np.array([-1, -1, 1, 1], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([-1, -1, 1, -1], dtype=np.int64),
            rejected_mask=np.array([False, True, False, True]),
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            prediction=pred,
            majority_class=-1,
            classes=[-1, 1],
        )
        # Reject-as-wrong: class -1 has TP=1, FP=0, FN=1 -> F1 = 2/3
        #                  class +1 has TP=1, FP=0, FN=1 -> F1 = 2/3
        assert metrics.accuracy_reject_as_wrong == pytest.approx(0.5)
        assert metrics.f1_macro_reject_as_wrong == pytest.approx(2.0 / 3.0)

    def test_classes_none_includes_accepted_predicted_classes(self) -> None:
        # y_true only has class 0, majority_class is 0, but accepted predictions include class 1.
        # With zero rejections, all three macro-F1 policies must agree.
        y_true = np.array([0, 0], dtype=np.int64)
        pred = PredictionResult(
            y_pred=np.array([0, 1], dtype=np.int64),
            rejected_mask=np.array([False, False]),
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            prediction=pred,
            majority_class=0,
            classes=None,
        )
        # Class 0: TP=1, FP=0, FN=1 -> F1=2/3; Class 1: TP=0, FP=1, FN=0 -> F1=0 -> macro=1/3
        assert metrics.f1_macro_majority_fallback == pytest.approx(1.0 / 3.0)
        assert metrics.f1_macro_reject_as_wrong == pytest.approx(1.0 / 3.0)
        assert metrics.accepted_f1_macro == pytest.approx(1.0 / 3.0)


class TestStructuralMetrics:
    """Verify exact structural metric formulas on synthetic automata and trees."""

    def test_acyclic_chain_uses_theoretical_alphabet_size(self) -> None:
        s0 = _DummyDetState("s0")
        s1 = _DummyDetState("s1")
        s2 = _DummyDetState("s2")
        s3 = _DummyDetState("s3")
        s0.transitions["A"] = s1
        s1.transitions["B"] = s2
        s2.transitions["A"] = s3
        automaton = _DummyDetAutomaton(initial_state=s0, states=[s0, s1, s2, s3])

        # Only 2 symbols ('A', 'B') appear, but theoretical encoder alphabet has |Sigma| = 4
        metrics = compute_deterministic_automaton_metrics(
            automaton, alphabet_size=4, n_classes=3
        )
        assert metrics.n_states == 4
        assert metrics.n_transitions == 3
        assert metrics.max_depth == 3
        assert metrics.transition_density == pytest.approx(3.0 / (4 * 4))
        assert metrics.is_input_complete is False
        expected_dl = 3 * (math.log2(4) + math.log2(4)) + 4 * math.log2(3)
        assert metrics.description_length == pytest.approx(expected_dl)

    def test_description_length_formulas_dfa_moore_alergia_and_trees(self) -> None:
        # 1. DFA / Moore exact formula with |S|=4, |T|=6, |Sigma|=2, K=2 and K=3
        s0 = _DummyDetState("s0")
        s1 = _DummyDetState("s1")
        s2 = _DummyDetState("s2")
        s3 = _DummyDetState("s3")
        s0.transitions = {"0": s1, "1": s2}
        s1.transitions = {"0": s2, "1": s3}
        s2.transitions = {"0": s3}
        s3.transitions = {"1": s0}
        det = _DummyDetAutomaton(initial_state=s0, states=[s0, s1, s2, s3])

        dfa_m = compute_deterministic_automaton_metrics(
            det, alphabet_size=2, n_classes=2
        )
        assert dfa_m.description_length == pytest.approx(
            6 * (math.log2(4) + math.log2(2)) + 4 * math.log2(2)
        )
        moore_m = compute_deterministic_automaton_metrics(
            det, alphabet_size=2, n_classes=3
        )
        assert moore_m.description_length == pytest.approx(
            6 * (math.log2(4) + math.log2(2)) + 4 * math.log2(3)
        )

        # Edge case: single-state automaton with |Sigma|=1, K=1 -> max(arg, 1) avoids domain errors
        single = _DummyDetState("only")
        single_auto = _DummyDetAutomaton(initial_state=single, states=[single])
        single_m = compute_deterministic_automaton_metrics(
            single_auto, alphabet_size=1, n_classes=1
        )
        assert single_m.description_length == pytest.approx(0.0)

        # 2. Alergia (Markov Chains): sum over classes c of
        #    |S_c| * log2(|Sigma|) + |T_c| * (log2(|S_c|) + 0.5 * log2(N_c))
        a0 = _DummyMcState("a0", "__START__")
        a1 = _DummyMcState("a1", "0")
        a2 = _DummyMcState("a2", "1")
        a0.transitions = [(a1, 1.0)]
        a1.transitions = [(a2, 0.5), (a1, 0.5)]
        mc_c0 = _DummyMarkovChain(initial_state=a0, states=[a0, a1, a2])

        b0 = _DummyMcState("b0", "__START__")
        b1 = _DummyMcState("b1", "1")
        b0.transitions = [(b1, 1.0)]
        b1.transitions = [(b1, 1.0)]
        mc_c1 = _DummyMarkovChain(initial_state=b0, states=[b0, b1])

        m_c0 = compute_markov_chain_metrics(mc_c0, alphabet_size=4, n_samples=16)
        m_c1 = compute_markov_chain_metrics(mc_c1, alphabet_size=4, n_samples=25)
        expected_c0 = 3 * math.log2(4) + 3 * (math.log2(3) + 0.5 * math.log2(16))
        expected_c1 = 2 * math.log2(4) + 2 * (math.log2(2) + 0.5 * math.log2(25))
        assert m_c0.description_length == pytest.approx(expected_c0)
        assert m_c1.description_length == pytest.approx(expected_c1)

        agg = aggregate_markov_chain_metrics([m_c0, m_c1])
        assert agg.description_length == pytest.approx(expected_c0 + expected_c1)

        # 3. decision_tree_discretized vs decision_tree_raw
        X = np.array(
            [[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]],
            dtype=np.float64,
        )
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        clf = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)

        # n_nodes=3, n_internal=1, n_leaves=2, d=3, K=2
        m_raw = compute_decision_tree_metrics(clf, n_bins=None)
        assert m_raw.description_length is None

        m_disc_l8 = compute_decision_tree_metrics(clf, n_bins=8)
        expected_l8 = 3 + 1 * (math.log2(3) + math.log2(7)) + 2 * math.log2(2)
        assert m_disc_l8.description_length == pytest.approx(expected_l8)

        # Edge case L=2 -> max(L - 1, 1) == 1 -> log2(1) == 0.0
        m_disc_l2 = compute_decision_tree_metrics(clf, n_bins=2)
        expected_l2 = 3 + 1 * (math.log2(3) + math.log2(1)) + 2 * math.log2(2)
        assert m_disc_l2.description_length == pytest.approx(expected_l2)

    def test_cyclic_automaton_bfs_depth_and_completeness(self) -> None:
        s0 = _DummyDetState("s0")
        s1 = _DummyDetState("s1")
        s2 = _DummyDetState("s2")
        # Complete over |Sigma| = 2 with cycles back to s0
        s0.transitions = {"0": s0, "1": s1}
        s1.transitions = {"0": s2, "1": s0}
        s2.transitions = {"0": s0, "1": s1}
        automaton = _DummyDetAutomaton(initial_state=s0, states=[s0, s1, s2])

        metrics_sigma2 = compute_deterministic_automaton_metrics(
            automaton, alphabet_size=2
        )
        assert metrics_sigma2.n_states == 3
        assert metrics_sigma2.n_transitions == 6
        assert metrics_sigma2.max_depth == 2  # BFS: s0=0, s1=1, s2=2
        assert metrics_sigma2.transition_density == pytest.approx(1.0)
        assert metrics_sigma2.is_input_complete is True

        # Same automaton evaluated against a larger theoretical alphabet |Sigma| = 4
        metrics_sigma4 = compute_deterministic_automaton_metrics(
            automaton, alphabet_size=4
        )
        assert metrics_sigma4.transition_density == pytest.approx(6.0 / (3 * 4))
        assert metrics_sigma4.is_input_complete is False

    def test_markov_chain_metrics_and_aggregation(self) -> None:
        # MC 1: 3 states, 3 positive transitions (1 zero-prob transition ignored), cycle s2->s0
        a0 = _DummyMcState("a0", "__START__")
        a1 = _DummyMcState("a1", "0")
        a2 = _DummyMcState("a2", "1")
        a0.transitions = [(a1, 1.0), (a2, 0.0)]
        a1.transitions = [(a2, 0.5), (a1, 0.5)]
        a2.transitions = []
        mc1 = _DummyMarkovChain(initial_state=a0, states=[a0, a1, a2])

        # MC 2: 2 states, 2 positive transitions
        b0 = _DummyMcState("b0", "__START__")
        b1 = _DummyMcState("b1", "1")
        b0.transitions = [(b1, 1.0)]
        b1.transitions = [(b1, 1.0)]
        mc2 = _DummyMarkovChain(initial_state=b0, states=[b0, b1])

        m1 = compute_markov_chain_metrics(mc1, alphabet_size=2)
        m2 = compute_markov_chain_metrics(mc2, alphabet_size=2)

        assert m1.n_states == 3
        assert m1.n_transitions == 3
        assert m1.max_depth == 2
        assert m1.transition_density == pytest.approx(3.0 / (3 * 2))
        assert m1.is_input_complete is False

        assert m2.n_states == 2
        assert m2.n_transitions == 2
        assert m2.max_depth == 1
        assert m2.transition_density == pytest.approx(2.0 / (2 * 2))
        assert m2.is_input_complete is False

        agg = aggregate_markov_chain_metrics([m1, m2])
        assert agg.n_states == 5
        assert agg.n_transitions == 5
        assert agg.max_depth == 2
        assert agg.transition_density == pytest.approx(
            (m1.transition_density + m2.transition_density) / 2.0
        )
        assert agg.is_input_complete is False

    def test_decision_tree_structural_metrics(self) -> None:
        unfitted = DecisionTreeClassifier(random_state=42)
        with pytest.raises(NotFittedError):
            compute_decision_tree_metrics(unfitted)

        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        clf = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
        metrics = compute_decision_tree_metrics(clf)

        assert metrics.n_states == 3  # 1 root + 2 leaves
        assert metrics.n_transitions == 2
        assert metrics.max_depth == 1
        assert metrics.transition_density is None
        assert metrics.is_input_complete is True

    def test_structural_metrics_reject_alphabet_size_smaller_than_observed(self) -> None:
        s0 = _DummyDetState("s0")
        s1 = _DummyDetState("s1")
        s0.transitions = {"A": s1, "B": s1, "C": s0}
        automaton = _DummyDetAutomaton(initial_state=s0, states=[s0, s1])
        with pytest.raises(ValueError, match="alphabet_size"):
            compute_deterministic_automaton_metrics(automaton, alphabet_size=2)

        m0 = _DummyMcState("m0", "__START__")
        m1 = _DummyMcState("m1", "A")
        m2 = _DummyMcState("m2", "B")
        m3 = _DummyMcState("m3", "C")
        m0.transitions = [(m1, 0.4), (m2, 0.3), (m3, 0.3)]
        mc = _DummyMarkovChain(initial_state=m0, states=[m0, m1, m2, m3])
        with pytest.raises(ValueError, match="alphabet_size"):
            compute_markov_chain_metrics(mc, alphabet_size=2)

    def test_single_state_and_unreachable_state_bfs_depth(self) -> None:
        s0 = _DummyDetState("s0")
        s0.transitions = {"0": s0, "1": s0}
        unreachable = _DummyDetState("s_dead")
        unreachable.transitions = {"0": unreachable, "1": unreachable}
        automaton = _DummyDetAutomaton(initial_state=s0, states=[s0, unreachable])
        metrics = compute_deterministic_automaton_metrics(automaton, alphabet_size=2)
        assert metrics.max_depth == 0
        assert metrics.n_states == 2
        assert metrics.n_transitions == 4
        assert metrics.transition_density == pytest.approx(1.0)


class TestRPNILearners:
    """Verify RPNIDFALearner and RPNIMooreLearner behavior, collisions, and rejections."""

    def test_rpni_dfa_learns_xor_binary_language(self) -> None:
        sequences = [
            ("0", "0"),
            ("0", "1"),
            ("1", "0"),
            ("1", "1"),
        ]
        y = np.array([0, 1, 1, 0], dtype=np.int64)

        learner = RPNIDFALearner(alphabet_size=2, algorithm="gsm", random_seed=42)
        assert learner.name == "rpni_dfa"
        assert learner.input_representation == "sequences"
        assert learner.supports_multiclass is False
        assert not learner.is_fitted

        learner.fit(sequences, y)
        assert learner.is_fitted
        assert "random_seed" not in learner.get_hyperparams()

        pred = learner.predict(sequences)
        np.testing.assert_array_equal(pred.rejected_mask, np.zeros(4, dtype=np.bool_))
        np.testing.assert_array_equal(pred.y_pred, y)

        struct = learner.get_structural_metrics()
        assert struct.n_states >= 1
        assert struct.n_transitions >= 1
        assert struct.transition_density is not None
        assert 0.0 <= struct.transition_density <= 1.0
        assert struct.description_length is not None
        assert struct.description_length == pytest.approx(
            struct.n_transitions
            * (math.log2(max(struct.n_states, 1)) + math.log2(2))
            + struct.n_states * math.log2(2)
        )

    def test_rpni_dfa_resolves_training_collisions_deterministically(self) -> None:
        # ("0", "0"): 2 votes for class 1, 1 vote for class 0 -> winner 1 (3 colliding samples)
        # ("1", "1"): 1 vote for class 0, 1 vote for class 1 -> tie!
        # Global counts: class 1 has 4 samples, class 0 has 3 samples -> winner 1 (2 colliding samples)
        # ("0", "1"): 1 vote for class 0 -> clean winner 0
        # ("1", "0"): 1 vote for class 1 -> clean winner 1
        sequences = [
            ("0", "0"),
            ("0", "0"),
            ("0", "0"),
            ("1", "1"),
            ("1", "1"),
            ("0", "1"),
            ("1", "0"),
        ]
        y = np.array([1, 1, 0, 0, 1, 0, 1], dtype=np.int64)

        learner = RPNIDFALearner(alphabet_size=2, random_seed=42).fit(sequences, y)
        # 5 out of 7 samples belong to colliding sequences
        assert compute_conflict_rate(sequences, y) == pytest.approx(5.0 / 7.0)

        probe = [("0", "0"), ("1", "1"), ("0", "1"), ("1", "0")]
        pred = learner.predict(probe)
        assert not np.any(pred.rejected_mask)
        np.testing.assert_array_equal(pred.y_pred, np.array([1, 1, 0, 1]))

    def test_rpni_dfa_raises_on_multiclass_and_single_class(self) -> None:
        seqs = [("0",), ("1",), ("0", "1")]
        learner = RPNIDFALearner(alphabet_size=2)
        with pytest.raises(ValueError, match="binary classification"):
            learner.fit(seqs, np.array([0, 1, 2]))
        with pytest.raises(ValueError, match="binary classification"):
            learner.fit(seqs, np.array([0, 0, 0]))

    def test_rpni_dfa_rejects_unseen_symbol_when_incomplete(self) -> None:
        seqs = [("A", "A"), ("B", "B")]
        y = np.array([0, 1], dtype=np.int64)
        learner = RPNIDFALearner(
            alphabet_size=4, input_completeness=None, random_seed=42
        ).fit(seqs, y)

        # Symbol 'C' was never seen in training -> must be explicitly rejected
        pred = learner.predict([("A", "A"), ("C", "A"), ("B", "C")])
        assert pred.rejected_mask.tolist() == [False, True, True]
        assert pred.y_pred[0] == 0
        assert pred.y_pred[1] == -1
        assert pred.y_pred[2] == -1

        # Theoretical alphabet_size=4 controls transition_density and completeness
        struct = learner.get_structural_metrics()
        assert struct.is_input_complete is False
        assert struct.transition_density == pytest.approx(
            struct.n_transitions / (struct.n_states * 4)
        )

    def test_rpni_moore_multiclass_collisions_and_sink_state_rejection(self) -> None:
        seqs = [
            ("A", "A"),
            ("A", "A"),
            ("A", "A"),  # collision: two 0s, one 2 -> winner 0
            ("B", "B"),
            ("C", "C"),
        ]
        y = np.array([0, 0, 2, 1, 2], dtype=np.int64)

        learner = RPNIMooreLearner(
            alphabet_size=4, algorithm="gsm", input_completeness=None, random_seed=42
        )
        assert learner.name == "rpni_moore"
        assert learner.supports_multiclass is True
        learner.fit(seqs, y)

        assert compute_conflict_rate(seqs, y) == pytest.approx(3.0 / 5.0)
        m_struct = learner.get_structural_metrics()
        assert m_struct.description_length is not None
        assert m_struct.description_length == pytest.approx(
            m_struct.n_transitions
            * (math.log2(max(m_struct.n_states, 1)) + math.log2(4))
            + m_struct.n_states * math.log2(3)
        )

        pred = learner.predict([("A", "A"), ("B", "B"), ("C", "C"), ("D", "A")])
        assert pred.rejected_mask.tolist() == [False, False, False, True]
        assert pred.y_pred.tolist() == [0, 1, 2, -1]

        # When input_completeness="sink_state", AALpy assigns output "sink_state"
        # to the sink state; RPNIMooreLearner must mark it rejected instead of crashing.
        sink_learner = RPNIMooreLearner(
            alphabet_size=3,
            algorithm="classic",
            input_completeness="sink_state",
            random_seed=42,
        ).fit([("A", "A"), ("B", "B"), ("A", "B")], np.array([0, 1, 2]))
        sink_pred = sink_learner.predict([("A", "A"), ("B", "A")])
        assert sink_pred.rejected_mask[0] == False
        assert sink_pred.y_pred[0] == 0
        # If ("B", "A") lands on sink_state, it is cleanly rejected with -1 (never crashes)
        if sink_pred.rejected_mask[1]:
            assert sink_pred.y_pred[1] == -1

    def test_rpni_learners_raise_not_fitted_before_fit(self) -> None:
        for learner in (RPNIDFALearner(), RPNIMooreLearner()):
            with pytest.raises(NotFittedError):
                learner.predict([("0", "1")])
            with pytest.raises(NotFittedError):
                learner.get_structural_metrics()

    def test_rpni_predict_resets_state_across_sequences_and_refit_has_no_leakage(
        self,
    ) -> None:
        # Mix rejected and accepted sequences repeatedly to confirm no residual
        # automaton state leaks from one sequence to the next.
        seqs = [("A", "A"), ("B", "B")]
        y = np.array([0, 1], dtype=np.int64)
        for learner in (
            RPNIDFALearner(alphabet_size=3, random_seed=42),
            RPNIMooreLearner(alphabet_size=3, random_seed=42),
        ):
            learner.fit(seqs, y)
            probe = [("A", "C"), ("B", "B"), ("C", "A"), ("A", "A"), ("B", "C")]
            pred1 = learner.predict(probe)
            pred2 = learner.predict(probe)
            assert pred1.rejected_mask.tolist() == [True, False, True, False, True]
            assert pred1.y_pred.tolist() == [-1, 1, -1, 0, -1]
            np.testing.assert_array_equal(pred1.y_pred, pred2.y_pred)
            np.testing.assert_array_equal(pred1.rejected_mask, pred2.rejected_mask)

            # Refitting on flipped labels replaces all learned state cleanly
            learner.fit(seqs, np.array([1, 0], dtype=np.int64))
            refit_pred = learner.predict([("A", "A"), ("B", "B")])
            assert refit_pred.rejected_mask.tolist() == [False, False]
            assert refit_pred.y_pred.tolist() == [1, 0]

    def test_rpni_conflict_third_level_tie_break_prefers_smallest_class_id(self) -> None:
        # Local votes tied (1 vs 1) AND global counts tied (1 vs 1) -> smallest class_id (2 < 5) wins
        seqs = [("0", "0"), ("0", "0")]
        y = np.array([5, 2], dtype=np.int64)
        learner = RPNIDFALearner(alphabet_size=2).fit(seqs, y)
        assert compute_conflict_rate(seqs, y) == pytest.approx(1.0)
        pred = learner.predict([("0", "0")])
        assert not pred.rejected_mask[0]
        assert pred.y_pred[0] == 2

    def test_sequence_learners_reject_too_small_alphabet_size(self) -> None:
        seqs = [("A", "B"), ("C", "A")]
        y = np.array([0, 1], dtype=np.int64)
        for learner in (
            RPNIDFALearner(alphabet_size=2),
            RPNIMooreLearner(alphabet_size=2),
            AlergiaLearner(alphabet_size=2),
        ):
            with pytest.raises(ValueError, match="alphabet_size"):
                learner.fit(seqs, y)


class TestAlergiaLearner:
    """Verify One-MC-per-class Alergia classifier, MAP vs MLE, and rejections."""

    def test_alergia_multiclass_classification_and_rejection(self) -> None:
        # Three well-separated 3-symbol classes over alphabet {'A', 'B', 'C', 'D'}
        seqs = (
            [("A", "A", "A")] * 15
            + [("B", "B", "B")] * 15
            + [("C", "C", "C")] * 15
        )
        y = np.array([0] * 15 + [1] * 15 + [2] * 15, dtype=np.int64)

        learner = AlergiaLearner(alphabet_size=4, eps=0.05, random_seed=42)
        assert learner.name == "alergia"
        assert learner.input_representation == "sequences"
        assert learner.supports_multiclass is True

        learner.fit(seqs, y)
        assert "random_seed" not in learner.get_hyperparams()
        assert set(learner.models.keys()) == {0, 1, 2}

        pred = learner.predict(
            [
                ("A", "A", "A"),
                ("B", "B", "B"),
                ("C", "C", "C"),
                ("D", "D", "D"),  # unseen under all 3 MCs -> rejected
            ]
        )
        assert pred.rejected_mask.tolist() == [False, False, False, True]
        assert pred.y_pred.tolist() == [0, 1, 2, -1]

        # Verify aggregated structural metrics match manual per-class aggregation (including DL)
        agg = learner.get_structural_metrics()
        per_class = [
            compute_markov_chain_metrics(mc, alphabet_size=4, n_samples=15)
            for _, mc in sorted(learner.models.items())
        ]
        expected = aggregate_markov_chain_metrics(per_class)
        assert agg == expected
        assert agg.description_length is not None
        assert agg.description_length > 0.0

    def test_alergia_map_vs_mle_with_imbalanced_priors(self) -> None:
        # Class 0 has 18 copies of ("0", "0"), Class 1 has 2 copies of ("0", "0")
        # Both MCs assign P(("0", "0") | M_c) = 1.0, so:
        # - Under MAP (use_class_priors=True): class 0 strictly wins due to higher prior.
        # - Under MLE (use_class_priors=False): likelihoods tie at 0.0 -> tie-break
        #   prefers higher class prior; test flipped class IDs to verify prior effect.
        seqs = [("0", "0")] * 2 + [("0", "0")] * 18
        # Class 0 has 2 samples, Class 1 has 18 samples -> prior(1) > prior(0)
        y = np.array([0] * 2 + [1] * 18, dtype=np.int64)

        map_learner = AlergiaLearner(
            alphabet_size=2, use_class_priors=True, random_seed=42
        ).fit(seqs, y)
        pred_map = map_learner.predict([("0", "0")])
        assert not pred_map.rejected_mask[0]
        assert pred_map.y_pred[0] == 1

        # Now give Class 0 slightly higher likelihood than Class 1, but Class 1 huge prior:
        # Class 0: 2 x ("0", "0") -> P(("0","0") | M_0) = 1.0, prior = 2/22
        # Class 1: 15 x ("0", "0") + 5 x ("0", "1") -> P(("0","0") | M_1) = 0.75, prior = 20/22
        # MAP: log(1.0) + log(2/22) = log(2/22) < log(0.75) + log(20/22) = log(15/22) -> Class 1
        # MLE: log(1.0) > log(0.75) -> Class 0
        seqs2 = [("0", "0")] * 2 + [("0", "0")] * 15 + [("0", "1")] * 5
        y2 = np.array([0] * 2 + [1] * 20, dtype=np.int64)

        map_clf = AlergiaLearner(alphabet_size=2, use_class_priors=True).fit(seqs2, y2)
        mle_clf = AlergiaLearner(alphabet_size=2, use_class_priors=False).fit(seqs2, y2)

        assert map_clf.predict([("0", "0")]).y_pred[0] == 1
        assert mle_clf.predict([("0", "0")]).y_pred[0] == 0

    def test_alergia_validation_and_not_fitted(self) -> None:
        for bad_eps in (0.0, -0.1, 2.5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                AlergiaLearner(eps=bad_eps)

        learner = AlergiaLearner(alphabet_size=2)
        with pytest.raises(NotFittedError):
            learner.predict([("0", "1")])
        with pytest.raises(ValueError, match="reserved start_symbol"):
            learner.fit([("__START__", "0")], np.array([0]))

    def test_alergia_eps_auto_handles_small_and_normal_classes(self) -> None:
        # Small classes have total_steps = 2 (< 5), where AALpy's raw 10 / total_steps
        # would exceed 2.0 and crash with math domain error unless safely clamped.
        small_seqs = [("0", "1"), ("1", "0")]
        small_y = np.array([0, 1], dtype=np.int64)
        small_clf = AlergiaLearner(alphabet_size=2, eps="auto").fit(small_seqs, small_y)
        pred = small_clf.predict([("0", "1"), ("1", "0"), ("1", "1")])
        assert pred.y_pred.tolist() == [0, 1, -1]
        assert pred.rejected_mask.tolist() == [False, False, True]

    def test_alergia_log_likelihood_no_underflow_and_zero_prob_handling(self) -> None:
        # 1. Long sequence (2000 steps of prob 0.5): 0.5**2000 underflows to 0.0 in float64,
        #    but log-likelihood must stay exact without underflow.
        s0 = _DummyMcState("s0", "__START__")
        s1 = _DummyMcState("s1", "0")
        s2 = _DummyMcState("s2", "1")
        s0.transitions = [(s1, 0.5), (s2, 0.5)]
        s1.transitions = [(s1, 0.5), (s2, 0.5)]
        s2.transitions = [(s1, 0.0), (s2, 1.0)]  # explicit p == 0.0 transition
        mc: Any = _DummyMarkovChain(initial_state=s0, states=[s0, s1, s2])

        long_ll = _markov_chain_log_likelihood(mc, ("0",) * 2000)
        assert long_ll == pytest.approx(2000 * math.log(0.5))

        # 2. Explicit p == 0.0 transition ("1", "0") must return -inf cleanly (no ValueError)
        zero_ll = _markov_chain_log_likelihood(mc, ("1", "0"))
        assert zero_ll == -math.inf

        # 3. Multi-path extreme-ratio branch (1e-300 * 1e-30 underflows in linear space)
        m0 = _DummyMcState("m0", "__START__")
        m1 = _DummyMcState("m1", "0")
        m2 = _DummyMcState("m2", "0")
        m3 = _DummyMcState("m3", "1")
        m0.transitions = [(m1, 1.0 - 1e-300), (m2, 1e-300)]
        m1.transitions = []
        m2.transitions = [(m3, 1e-30)]
        m3.transitions = []
        mc_multi: Any = _DummyMarkovChain(initial_state=m0, states=[m0, m1, m2, m3])
        multi_ll = _markov_chain_log_likelihood(mc_multi, ("0", "1"))
        assert multi_ll == pytest.approx(math.log(1e-300) + math.log(1e-30))


class TestDecisionTreeLearnerAndIntegration:
    """Verify DecisionTree baselines, factory, and encoder-to-learner pipeline."""

    @pytest.mark.parametrize(
        ("mode", "expected_name", "expected_repr"),
        [
            ("discretized", "decision_tree_discretized", "discretized"),
            ("raw", "decision_tree_raw", "raw"),
        ],
    )
    def test_decision_tree_modes_and_metrics(
        self,
        mode: Any,
        expected_name: str,
        expected_repr: str,
    ) -> None:
        rng = np.random.default_rng(42)
        X = np.vstack(
            [
                rng.normal(loc=-2.0, scale=0.3, size=(30, 3)),
                rng.normal(loc=2.0, scale=0.3, size=(30, 3)),
            ]
        )
        y = np.array([0] * 30 + [1] * 30, dtype=np.int64)

        learner = DecisionTreeLearner(
            mode=mode,
            max_depth=3,
            n_bins=4 if mode == "discretized" else None,
            random_seed=42,
        )
        assert learner.name == expected_name
        assert learner.input_representation == expected_repr
        assert learner.supports_multiclass is True
        assert "random_seed" not in learner.get_hyperparams()

        with pytest.raises(NotFittedError):
            learner.predict(X)

        learner.fit(X, y)

        pred = learner.predict(X)
        assert not np.any(pred.rejected_mask)
        assert np.mean(pred.y_pred == y) == pytest.approx(1.0)

        empty_pred = learner.predict(np.empty((0, 3)))
        assert empty_pred.y_pred.shape == (0,)
        assert empty_pred.rejected_mask.shape == (0,)

        struct = learner.get_structural_metrics()
        assert struct.n_states >= 3
        assert struct.n_transitions == struct.n_states - 1
        assert struct.max_depth <= 3
        assert struct.transition_density is None
        assert struct.is_input_complete is True
        if mode == "discretized":
            assert struct.description_length is not None
            assert struct.description_length > 0.0
        else:
            assert struct.description_length is None

        # Reproducibility with same random_seed
        learner2 = DecisionTreeLearner(mode=mode, max_depth=3, random_seed=42).fit(X, y)
        np.testing.assert_array_equal(
            learner.predict(X).y_pred, learner2.predict(X).y_pred
        )

    def test_end_to_end_decoupled_encoder_learner_metrics_pipeline(self) -> None:
        rng = np.random.default_rng(7)
        X_train = np.vstack(
            [
                rng.normal(loc=-3.0, scale=0.4, size=(40, 2)),
                rng.normal(loc=3.0, scale=0.4, size=(40, 2)),
            ]
        )
        y_train = np.array([0] * 40 + [1] * 40, dtype=np.int64)
        X_test = np.vstack(
            [
                rng.normal(loc=-3.0, scale=0.4, size=(15, 2)),
                rng.normal(loc=3.0, scale=0.4, size=(15, 2)),
            ]
        )
        y_test = np.array([0] * 15 + [1] * 15, dtype=np.int64)

        encoder = GrayCodeEncoder(n_bins=4, strategy="quantile", random_seed=42)
        seq_train = encoder.fit(X_train).transform_sequences(X_train)
        seq_test = encoder.transform_sequences(X_test)
        disc_train = encoder.discretize(X_train)
        disc_test = encoder.discretize(X_test)
        majority_class = compute_majority_class(y_train)

        learners: list[BaseLearner] = [
            create_learner("rpni_dfa", alphabet_size=len(encoder.alphabet)),
            create_learner("rpni_moore", alphabet_size=len(encoder.alphabet)),
            create_learner("alergia", alphabet_size=len(encoder.alphabet)),
            create_learner("decision_tree_discretized", random_seed=42),
            create_learner("decision_tree_raw", random_seed=42),
        ]

        for learner in learners:
            if learner.input_representation == "sequences":
                learner.fit(seq_train, y_train)
                pred_test = learner.predict(seq_test)
            elif learner.input_representation == "discretized":
                learner.fit(disc_train, y_train)
                pred_test = learner.predict(disc_test)
            else:
                learner.fit(X_train, y_train)
                pred_test = learner.predict(X_test)

            perf = evaluate_predictions(
                y_true=y_test,
                prediction=pred_test,
                majority_class=majority_class,
                classes=[0, 1],
            )
            struct = learner.get_structural_metrics()

            assert perf.accuracy_majority_fallback >= 0.8
            assert 0.0 <= perf.rejection_rate <= 1.0
            assert struct.n_states >= 1
            assert isinstance(learner.get_hyperparams(), dict)

    def test_symbolic_encoder_theoretical_alphabet_size_in_learner(self) -> None:
        X = np.array([[0.0], [0.1], [3.9], [4.0]])
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        enc = SymbolicEncoder(n_bins=6, strategy="uniform").fit(X)
        seqs = enc.transform_sequences(X)

        learner = RPNIMooreLearner(alphabet_size=len(enc.alphabet)).fit(seqs, y)
        struct = learner.get_structural_metrics()
        # Theoretical alphabet has 6 symbols ('A'..'F'), though only 2 bins are populated
        assert struct.transition_density == pytest.approx(
            struct.n_transitions / (struct.n_states * 6)
        )
        assert struct.is_input_complete is False

    def test_create_learner_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported learner"):
            create_learner("nonexistent_learner")
