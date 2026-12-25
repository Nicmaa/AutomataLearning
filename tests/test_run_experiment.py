"""End-to-end and unit tests for src/run_experiment.py."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.datasets import TabularDataset
from src.encoders import BaseEncoder, VerticalPositionalEncoder
from src.encoders import compute_feature_order as real_compute_feature_order
from src.metrics import compute_majority_class as real_compute_majority_class
from src.run_experiment import (
    DEFAULT_ALERGIA_EPS,
    DEFAULT_DISCRETIZATIONS,
    DEFAULT_ENCODINGS,
    DEFAULT_FEATURE_ORDERS,
    DEFAULT_LEARNERS,
    DEFAULT_N_BINS,
    DEFAULT_VERTICAL_BASE_PRECISIONS,
    PER_FOLD_COLUMNS,
    SUMMARY_GROUP_COLUMNS,
    ExperimentConfig,
    aggregate_summary,
    allocate_output_paths,
    build_arg_parser,
    config_from_args,
    main,
    run_experiments,
)


def _make_synthetic_dataset(
    name: str,
    *,
    n_classes: int,
    samples_per_class: int = 12,
    n_features: int = 3,
    seed: int = 123,
) -> TabularDataset:
    """Create a fast, separable synthetic TabularDataset without network calls."""
    rng = np.random.default_rng(seed)
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for cls in range(n_classes):
        center = np.full(n_features, float(cls * 4.0), dtype=np.float64)
        X_cls = center + rng.normal(loc=0.0, scale=0.6, size=(samples_per_class, n_features))
        X_parts.append(X_cls)
        y_parts.append(np.full(samples_per_class, cls, dtype=np.int64))

    X = np.vstack(X_parts).astype(np.float64)
    y = np.concatenate(y_parts).astype(np.int64)
    return TabularDataset(
        name=name,
        uci_id=900 + n_classes,
        X=X,
        y=y,
        feature_names=tuple(f"f{i}" for i in range(n_features)),
        class_names=tuple(f"class_{c}" for c in range(n_classes)),
    )


def _make_synthetic_loader() -> dict[str, TabularDataset]:
    return {
        "synth_bin": _make_synthetic_dataset(
            "synth_bin", n_classes=2, samples_per_class=12, n_features=3, seed=11
        ),
        "synth_multi": _make_synthetic_dataset(
            "synth_multi", n_classes=3, samples_per_class=10, n_features=3, seed=22
        ),
    }


def test_smoke_kfold_end_to_end_deduplication_and_multiclass_skip(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fast end-to-end smoke test (2 folds, 1 bin count) verifying CSV outputs,
    DecisionTree deduplication, and controlled RPNI-DFA skip on multiclass.
    """
    datasets = _make_synthetic_loader()
    config = ExperimentConfig(
        datasets=("synth_bin", "synth_multi"),
        validation_mode="kfold",
        n_splits=2,
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("uniform", "quantile"),
        encodings=DEFAULT_ENCODINGS,
        vertical_base_precisions=((2, 1), (2, 2)),
        learners=DEFAULT_LEARNERS,
        tag="smoke",
        output_dir=tmp_path,
    )

    with caplog.at_level(logging.INFO, logger="src.run_experiment"):
        result = run_experiments(config, dataset_loader=lambda name: datasets[name])

    # 1. Both CSV files exist and match expected naming pattern
    assert result.per_fold_path.exists()
    assert result.summary_path.exists()
    assert result.per_fold_path.name.startswith("exp_")
    assert result.per_fold_path.name.endswith("_smoke.csv")
    assert result.summary_path.name == f"{result.run_id}_summary.csv"

    per_fold_disk = pd.read_csv(result.per_fold_path)
    summary_disk = pd.read_csv(result.summary_path)

    # 2. Schema completeness (including feature_order, description_length, n_runs, n_seeds)
    assert tuple(per_fold_disk.columns) == PER_FOLD_COLUMNS
    assert "random_seed" not in SUMMARY_GROUP_COLUMNS
    assert "feature_order" in SUMMARY_GROUP_COLUMNS
    for col in SUMMARY_GROUP_COLUMNS:
        assert col in summary_disk.columns
    for expected_summary_col in (
        "n_runs",
        "n_seeds",
        "train_accuracy_mean",
        "train_accuracy_std",
        "train_conflict_rate_mean",
        "accuracy_majority_fallback_mean",
        "accuracy_majority_fallback_std",
        "accuracy_reject_as_wrong_mean",
        "rejection_rate_mean",
        "n_states_mean",
        "transition_density_mean",
        "description_length_mean",
        "description_length_std",
        "train_time_s_mean",
        "predict_time_s_mean",
        "is_input_complete_rate",
    ):
        assert expected_summary_col in summary_disk.columns

    # Metadata populated
    assert (per_fold_disk["run_id"] == result.run_id).all()
    assert per_fold_disk["timestamp"].notna().all()
    assert per_fold_disk["git_commit"].notna().all()
    assert (per_fold_disk["feature_order"] == "original").all()
    assert (per_fold_disk["feature_permutation"] == "0,1,2").all()

    # 3. Controlled skip of RPNI-DFA on multiclass (synth_multi has 3 classes)
    assert "synth_multi:rpni_dfa" in result.skipped_combinations
    assert "synth_bin:rpni_dfa" not in result.skipped_combinations
    assert any(
        "Skipping learner 'rpni_dfa'" in rec.message and "synth_multi" in rec.message
        for rec in caplog.records
    )

    multi_df = per_fold_disk[per_fold_disk["dataset"] == "synth_multi"]
    bin_df = per_fold_disk[per_fold_disk["dataset"] == "synth_bin"]
    assert (multi_df["learner"] == "rpni_dfa").sum() == 0
    # Binary dataset:
    #   horizontal: 2 folds * 1 n_bins * 2 discretizations * 3 encodings = 12 rows
    #   vertical:   2 folds * 2 (base, precision) * 2 discretizations * 2 modes = 16 rows
    #   total rpni_dfa rows on synth_bin = 28
    assert (bin_df["learner"] == "rpni_dfa").sum() == 28

    # 4. Strict deduplication of decision_tree_raw:
    #    exactly 1 row per (dataset, seed, fold) -> 2 rows per dataset (4 total)
    dt_raw = per_fold_disk[per_fold_disk["learner"] == "decision_tree_raw"]
    assert len(dt_raw) == 4
    assert dt_raw["n_bins"].isna().all()
    assert dt_raw["base"].isna().all()
    assert dt_raw["precision"].isna().all()
    assert (dt_raw["discretization"] == "none").all()
    assert (dt_raw["encoding"] == "raw").all()
    assert dt_raw["alphabet_size"].isna().all()
    assert dt_raw["transition_density"].isna().all()
    assert dt_raw["description_length"].isna().all()
    assert (dt_raw["train_conflict_rate"] == 0.0).all()
    assert (dt_raw["rejection_rate"] == 0.0).all()
    assert not dt_raw.duplicated(
        subset=["dataset", "random_seed", "fold_idx"]
    ).any()

    # 5. Strict deduplication of decision_tree_discretized:
    #    exactly 1 row per (dataset, seed, fold, n_bins, discretization)
    #    -> 2 datasets * 2 folds * 1 n_bins * 2 discretizations = 8 rows
    dt_disc = per_fold_disk[per_fold_disk["learner"] == "decision_tree_discretized"]
    assert len(dt_disc) == 8
    assert (dt_disc["n_bins"] == 2).all()
    assert dt_disc["base"].isna().all()
    assert dt_disc["precision"].isna().all()
    assert (dt_disc["encoding"] == "discretized").all()
    assert dt_disc["alphabet_size"].isna().all()
    assert dt_disc["transition_density"].isna().all()
    assert dt_disc["description_length"].notna().all()
    assert (dt_disc["rejection_rate"] == 0.0).all()
    assert not dt_disc.duplicated(
        subset=["dataset", "random_seed", "fold_idx", "n_bins", "discretization"]
    ).any()

    # 6. Verify vertical positional rows log discretization as uniform/quantile
    horiz_seq = per_fold_disk[
        per_fold_disk["encoding"].isin(["binary", "gray", "symbolic"])
    ]
    assert horiz_seq["base"].isna().all()
    assert horiz_seq["precision"].isna().all()
    assert (horiz_seq["alphabet_size"] == 2).all()
    assert horiz_seq["description_length"].notna().all()

    vert_rows = per_fold_disk[
        per_fold_disk["encoding"].isin(["vertical_tuple", "vertical_flat"])
    ]
    # synth_bin: 2 folds * 2 configs * 2 discretizations * 2 modes * 3 learners = 48
    # synth_multi: 2 folds * 2 configs * 2 discretizations * 2 modes * 2 learners = 32
    assert len(vert_rows) == 80
    assert set(vert_rows["discretization"].unique()) == {"uniform", "quantile"}
    assert vert_rows["n_bins"].isna().all()
    assert vert_rows["base"].notna().all()
    assert vert_rows["precision"].notna().all()
    assert vert_rows["description_length"].notna().all()
    observed_bp = set(
        zip(
            vert_rows["base"].astype(int).tolist(),
            vert_rows["precision"].astype(int).tolist(),
            strict=True,
        )
    )
    assert observed_bp == {(2, 1), (2, 2)}

    # Verify theoretical alphabet_size for vertical_tuple (base**3) and vertical_flat (base)
    v_tuple = vert_rows[vert_rows["encoding"] == "vertical_tuple"]
    v_flat = vert_rows[vert_rows["encoding"] == "vertical_flat"]
    assert (v_tuple["alphabet_size"].astype(int) == v_tuple["base"].astype(int) ** 3).all()
    assert (v_flat["alphabet_size"].astype(int) == v_flat["base"].astype(int)).all()

    # 7. Exact total row counts:
    #    synth_bin per fold: 1 (dt_raw) + 2 (dt_disc) + 2*3*3 (horiz) + 2*2*2*3 (vert) = 45 -> 90 total
    #    synth_multi per fold: 1 (dt_raw) + 2 (dt_disc) + 2*3*2 (horiz) + 2*2*2*2 (vert) = 31 -> 62 total
    assert len(bin_df) == 90
    assert len(multi_df) == 62
    assert len(per_fold_disk) == 152

    # Summary must preserve ALL unique configurations (including NaN keys)
    assert len(summary_disk) == 76
    assert (summary_disk["n_runs"] == 2).all()
    assert (summary_disk["n_seeds"] == 1).all()
    assert (summary_disk["learner"] == "decision_tree_raw").sum() == 2
    assert (summary_disk["learner"] == "decision_tree_discretized").sum() == 4
    assert (
        summary_disk[summary_disk["dataset"] == "synth_multi"]["learner"] == "rpni_dfa"
    ).sum() == 0

    # Verify vertical rows are aggregated properly in _summary.csv
    vert_summary = summary_disk[
        summary_disk["encoding"].isin(["vertical_tuple", "vertical_flat"])
    ]
    assert len(vert_summary) == 40
    assert set(vert_summary["discretization"].unique()) == {"uniform", "quantile"}
    assert vert_summary["n_bins"].isna().all()
    assert vert_summary["base"].notna().all()
    assert vert_summary["precision"].notna().all()
    assert (vert_summary["n_runs"] == 2).all()
    assert (vert_summary["n_seeds"] == 1).all()

    # 8. Verify valid JSON hyperparams without random_seed
    for raw_json in per_fold_disk["hyperparams_json"]:
        parsed = json.loads(raw_json)
        assert isinstance(parsed, dict)
        assert "random_seed" not in parsed

    # 9. Verify summary aggregation matches direct per-fold mean (DT raw and vertical)
    dt_raw_bin_folds = dt_raw[dt_raw["dataset"] == "synth_bin"]
    dt_raw_bin_summary = summary_disk[
        (summary_disk["dataset"] == "synth_bin")
        & (summary_disk["learner"] == "decision_tree_raw")
    ]
    assert len(dt_raw_bin_summary) == 1
    assert np.isclose(
        dt_raw_bin_summary["accuracy_majority_fallback_mean"].iloc[0],
        dt_raw_bin_folds["accuracy_majority_fallback"].mean(),
    )

    v_sample_folds = vert_rows[
        (vert_rows["dataset"] == "synth_bin")
        & (vert_rows["learner"] == "rpni_moore")
        & (vert_rows["discretization"] == "uniform")
        & (vert_rows["encoding"] == "vertical_flat")
        & (vert_rows["base"] == 2)
        & (vert_rows["precision"] == 2)
    ]
    v_sample_summary = vert_summary[
        (vert_summary["dataset"] == "synth_bin")
        & (vert_summary["learner"] == "rpni_moore")
        & (vert_summary["discretization"] == "uniform")
        & (vert_summary["encoding"] == "vertical_flat")
        & (vert_summary["base"] == 2)
        & (vert_summary["precision"] == 2)
    ]
    assert len(v_sample_folds) == 2
    assert len(v_sample_summary) == 1
    assert np.isclose(
        v_sample_summary["accuracy_reject_as_wrong_mean"].iloc[0],
        v_sample_folds["accuracy_reject_as_wrong"].mean(),
    )


def test_zero_data_leakage_encoder_fit_only_on_fold_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BaseEncoder.fit is strictly called only on each fold's X_train."""
    # Give every sample a unique first-column ID so we can identify train vs test rows
    n_samples = 24
    X = np.column_stack(
        [
            np.arange(n_samples, dtype=np.float64),
            np.linspace(0.0, 10.0, n_samples, dtype=np.float64),
        ]
    )
    y = np.array([0, 1] * (n_samples // 2), dtype=np.int64)
    dataset = TabularDataset(
        name="leak_check",
        uci_id=999,
        X=X,
        y=y,
        feature_names=("id_col", "val_col"),
        class_names=("c0", "c1"),
    )

    fitted_row_sets: list[set[float]] = []
    majority_train_lengths: list[int] = []
    original_fit = BaseEncoder.fit

    def spy_fit(self: BaseEncoder, X_in: np.ndarray) -> BaseEncoder:
        arr = np.asarray(X_in, dtype=np.float64)
        fitted_row_sets.append(set(arr[:, 0].tolist()))
        return original_fit(self, X_in)

    def spy_majority(y_in: np.ndarray) -> int:
        arr = np.asarray(y_in, dtype=np.int64)
        majority_train_lengths.append(int(arr.shape[0]))
        return real_compute_majority_class(arr)

    monkeypatch.setattr(BaseEncoder, "fit", spy_fit)
    monkeypatch.setattr("src.run_experiment.compute_majority_class", spy_majority)

    config = ExperimentConfig(
        datasets=("leak_check",),
        validation_mode="kfold",
        n_splits=3,
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("quantile",),
        encodings=("binary", "symbolic"),
        learners=("rpni_dfa", "decision_tree_discretized"),
        tag="leakage",
        output_dir=tmp_path,
    )
    run_experiments(config, dataset_loader=lambda _: dataset)

    # 3 folds * 1 n_bins * 1 strategy * 2 encodings = 6 fit calls
    assert len(fitted_row_sets) == 6
    # compute_majority_class called strictly once per fold on fold y_train (16 rows, never 24)
    assert majority_train_lengths == [16, 16, 16]
    all_ids = set(X[:, 0].tolist())
    # Every fit call must receive strictly a proper subset (2/3 of 24 = 16 rows), never all 24
    for row_ids in fitted_row_sets:
        assert len(row_ids) == 16
        assert row_ids < all_ids

    # The 3 folds must cover 3 distinct training subsets
    distinct_train_sets = {frozenset(s) for s in fitted_row_sets}
    assert len(distinct_train_sets) == 3


def test_aggregate_summary_handles_nan_and_preserves_decision_trees() -> None:
    """Verify aggregate_summary handles partial/all NaNs and NaN group keys cleanly."""

    def _base_row(
        *,
        learner: str,
        fold_idx: int,
        n_bins: int | None,
        discretization: str,
        encoding: str,
        alphabet_size: int | None,
        accepted_accuracy: float,
        accepted_f1_macro: float,
        transition_density: float | None,
        is_input_complete: bool | None,
    ) -> dict[str, object]:
        return {
            "run_id": "exp_nan_test",
            "timestamp": "2026-12-22T12:00:00",
            "git_commit": "abc1234",
            "dataset": "synth",
            "validation_mode": "kfold",
            "n_splits": 3,
            "fold_idx": fold_idx,
            "random_seed": 42,
            "n_bins": n_bins,
            "discretization": discretization,
            "encoding": encoding,
            "base": None,
            "precision": None,
            "feature_order": "original",
            "feature_permutation": "0,1",
            "alphabet_size": alphabet_size,
            "learner": learner,
            "hyperparams_json": "{}",
            "n_train_samples": 20,
            "train_conflict_rate": 0.0,
            "train_accuracy": 1.0,
            "train_f1_macro": 1.0,
            "train_rejection_rate": 0.0,
            "n_test_samples": 10,
            "n_accepted": 0 if np.isnan(accepted_accuracy) else 10,
            "n_rejected": 10 if np.isnan(accepted_accuracy) else 0,
            "rejection_rate": 1.0 if np.isnan(accepted_accuracy) else 0.0,
            "accuracy_majority_fallback": 0.5,
            "f1_macro_majority_fallback": 0.4,
            "accuracy_reject_as_wrong": 0.0 if np.isnan(accepted_accuracy) else accepted_accuracy,
            "f1_macro_reject_as_wrong": 0.0 if np.isnan(accepted_f1_macro) else accepted_f1_macro,
            "accepted_accuracy": accepted_accuracy,
            "accepted_f1_macro": accepted_f1_macro,
            "n_states": 10,
            "n_transitions": 20,
            "max_depth": 3,
            "transition_density": transition_density,
            "description_length": None if learner == "decision_tree_raw" else 100.0,
            "is_input_complete": is_input_complete,
            "train_time_s": 0.01,
            "predict_time_s": 0.001,
        }

    rows = [
        # Group 1 (partial NaN: 2 valid values, 1 NaN)
        _base_row(
            learner="rpni_dfa",
            fold_idx=0,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=0.8,
            accepted_f1_macro=0.75,
            transition_density=0.5,
            is_input_complete=False,
        ),
        _base_row(
            learner="rpni_dfa",
            fold_idx=1,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=float("nan"),
            accepted_f1_macro=float("nan"),
            transition_density=0.6,
            is_input_complete=True,
        ),
        _base_row(
            learner="rpni_dfa",
            fold_idx=2,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=1.0,
            accepted_f1_macro=0.95,
            transition_density=0.7,
            is_input_complete=False,
        ),
        # Group 2 (only 1 non-NaN value -> mean finite, std NaN)
        _base_row(
            learner="rpni_moore",
            fold_idx=0,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=0.9,
            accepted_f1_macro=0.88,
            transition_density=0.5,
            is_input_complete=False,
        ),
        _base_row(
            learner="rpni_moore",
            fold_idx=1,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=float("nan"),
            accepted_f1_macro=float("nan"),
            transition_density=0.5,
            is_input_complete=False,
        ),
        # Group 3 (all folds NaN -> mean NaN, std NaN)
        _base_row(
            learner="alergia",
            fold_idx=0,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=float("nan"),
            accepted_f1_macro=float("nan"),
            transition_density=0.4,
            is_input_complete=False,
        ),
        _base_row(
            learner="alergia",
            fold_idx=1,
            n_bins=4,
            discretization="quantile",
            encoding="symbolic",
            alphabet_size=4,
            accepted_accuracy=float("nan"),
            accepted_f1_macro=float("nan"),
            transition_density=0.4,
            is_input_complete=False,
        ),
        # Group 4 (decision_tree_raw with None n_bins & alphabet_size & transition_density)
        _base_row(
            learner="decision_tree_raw",
            fold_idx=0,
            n_bins=None,
            discretization="none",
            encoding="raw",
            alphabet_size=None,
            accepted_accuracy=0.95,
            accepted_f1_macro=0.95,
            transition_density=None,
            is_input_complete=True,
        ),
        _base_row(
            learner="decision_tree_raw",
            fold_idx=1,
            n_bins=None,
            discretization="none",
            encoding="raw",
            alphabet_size=None,
            accepted_accuracy=0.85,
            accepted_f1_macro=0.85,
            transition_density=None,
            is_input_complete=True,
        ),
    ]
    per_fold_df = pd.DataFrame(rows, columns=list(PER_FOLD_COLUMNS))
    for int_col in ("n_bins", "alphabet_size"):
        per_fold_df[int_col] = pd.array(per_fold_df[int_col], dtype="Int64")

    summary = aggregate_summary(
        per_fold_df,
        run_id="exp_nan_test",
        timestamp="2026-12-22T12:00:00",
        git_commit="abc1234",
    )
    assert len(summary) == 4

    # Partial NaN: mean/std over [0.8, 1.0]
    dfa_row = summary[summary["learner"] == "rpni_dfa"].iloc[0]
    assert dfa_row["n_runs"] == 3
    assert dfa_row["n_seeds"] == 1
    assert dfa_row["accepted_accuracy_mean"] == pytest.approx(0.9)
    assert dfa_row["accepted_accuracy_std"] == pytest.approx(
        float(np.std([0.8, 1.0], ddof=1))
    )
    assert dfa_row["is_input_complete_rate"] == pytest.approx(1.0 / 3.0)

    # Single valid value: mean finite, std NaN
    moore_row = summary[summary["learner"] == "rpni_moore"].iloc[0]
    assert moore_row["accepted_accuracy_mean"] == pytest.approx(0.9)
    assert np.isnan(moore_row["accepted_accuracy_std"])

    # All NaN: both mean and std are NaN
    alergia_row = summary[summary["learner"] == "alergia"].iloc[0]
    assert np.isnan(alergia_row["accepted_accuracy_mean"])
    assert np.isnan(alergia_row["accepted_accuracy_std"])

    # decision_tree_raw preserved with pd.NA keys and NaN transition_density / description_length
    dt_row = summary[summary["learner"] == "decision_tree_raw"].iloc[0]
    assert dt_row["n_runs"] == 2
    assert dt_row["n_seeds"] == 1
    assert pd.isna(dt_row["n_bins"])
    assert pd.isna(dt_row["alphabet_size"])
    assert np.isnan(dt_row["transition_density_mean"])
    assert np.isnan(dt_row["description_length_mean"])
    assert dt_row["accepted_accuracy_mean"] == pytest.approx(0.9)


def test_single_split_mode_and_val_eval(tmp_path: Path) -> None:
    """Verify single_split mode works for both test and validation evaluation."""
    datasets = _make_synthetic_loader()

    cfg_test = ExperimentConfig(
        datasets=("synth_bin",),
        validation_mode="single_split",
        test_size=0.25,
        val_size=0.0,
        eval_split="test",
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("quantile",),
        encodings=("symbolic",),
        learners=("rpni_moore", "decision_tree_raw"),
        tag="single_test",
        output_dir=tmp_path,
    )
    res_test = run_experiments(cfg_test, dataset_loader=lambda name: datasets[name])
    assert len(res_test.per_fold_df) == 2
    assert (res_test.per_fold_df["validation_mode"] == "single_split").all()
    assert (res_test.per_fold_df["n_splits"] == 1).all()
    assert (res_test.per_fold_df["fold_idx"] == 0).all()
    assert (res_test.per_fold_df["n_test_samples"] == 6).all()
    assert res_test.summary_df["accuracy_majority_fallback_std"].isna().all()

    cfg_val = ExperimentConfig(
        datasets=("synth_bin",),
        validation_mode="single_split",
        test_size=0.25,
        val_size=0.25,
        eval_split="val",
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("quantile",),
        encodings=("symbolic",),
        learners=("alergia",),
        tag="single_val",
        output_dir=tmp_path,
    )
    res_val = run_experiments(cfg_val, dataset_loader=lambda name: datasets[name])
    assert len(res_val.per_fold_df) == 1
    assert res_val.per_fold_df["n_train_samples"].iloc[0] == 12
    assert res_val.per_fold_df["n_test_samples"].iloc[0] == 6


def test_allocate_output_paths_never_overwrites(tmp_path: Path) -> None:
    """Verify repeated runs within the same second allocate progressive suffixes."""
    fixed_time = datetime(2026, 5, 1, 14, 30, 0)

    run_id_1, p1, s1 = allocate_output_paths(tmp_path, "exp001", now=fixed_time)
    assert run_id_1 == "exp_20260501_143000_exp001"
    p1.write_text("first", encoding="utf-8")
    s1.write_text("first_summary", encoding="utf-8")

    run_id_2, p2, s2 = allocate_output_paths(tmp_path, "exp001", now=fixed_time)
    assert run_id_2 == "exp_20260501_143000_exp001_01"
    assert p2 != p1
    assert s2 != s1
    p2.write_text("second", encoding="utf-8")

    run_id_3, p3, _ = allocate_output_paths(tmp_path, "exp001", now=fixed_time)
    assert run_id_3 == "exp_20260501_143000_exp001_02"
    assert p3 != p2
    assert p1.read_text(encoding="utf-8") == "first"


def test_cli_defaults_and_main_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI default values match specification and main() executes cleanly."""
    parser = build_arg_parser()
    default_args = parser.parse_args([])
    default_cfg = config_from_args(default_args)

    assert default_cfg.datasets == ("banknote", "iris")
    assert default_cfg.validation_mode == "kfold"
    assert default_cfg.n_splits == 5
    assert default_cfg.seeds == (42,)
    assert default_cfg.tag == "baseline"
    assert default_cfg.n_bins_list == DEFAULT_N_BINS == (2, 4, 8, 16)
    assert default_cfg.discretization_strategies == DEFAULT_DISCRETIZATIONS == (
        "uniform",
        "quantile",
    )
    assert default_cfg.encodings == DEFAULT_ENCODINGS
    assert default_cfg.vertical_base_precisions == DEFAULT_VERTICAL_BASE_PRECISIONS == (
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
    )
    assert default_cfg.alergia_eps == DEFAULT_ALERGIA_EPS == (0.05,)
    assert default_cfg.feature_orders == DEFAULT_FEATURE_ORDERS == ("original",)
    assert default_cfg.learners == DEFAULT_LEARNERS

    # Multi-value --seeds, --alergia-eps, and --feature-orders reach ExperimentConfig
    multi_args = parser.parse_args(
        [
            "--seeds",
            "42",
            "43",
            "44",
            "--alergia-eps",
            "0.005",
            "0.05",
            "auto",
            "--feature-orders",
            "original",
            "mutual_info",
            "random",
            "--vertical-configs",
            "2:2",
            "10:1",
        ]
    )
    multi_cfg = config_from_args(multi_args)
    assert multi_cfg.seeds == (42, 43, 44)
    assert multi_cfg.alergia_eps == (0.005, 0.05, "auto")
    assert multi_cfg.feature_orders == ("original", "mutual_info", "random")
    assert multi_cfg.vertical_base_precisions == ((2, 2), (10, 1))

    datasets = _make_synthetic_loader()
    monkeypatch.setattr(
        "src.run_experiment.load_uci_dataset",
        lambda name: datasets[name],
    )

    exit_code = main(
        [
            "--datasets",
            "synth_bin",
            "--validation-mode",
            "kfold",
            "--n-splits",
            "2",
            "--n-bins",
            "2",
            "--discretization",
            "quantile",
            "--encoding",
            "binary",
            "--learners",
            "rpni_dfa",
            "decision_tree_raw",
            "--seed",
            "7",
            "--tag",
            "cli_smoke",
            "--output-dir",
            str(tmp_path),
            "--quiet",
        ]
    )
    assert exit_code == 0

    csv_files = sorted(tmp_path.glob("exp_*_cli_smoke*.csv"))
    assert len(csv_files) == 2
    assert any(p.name.endswith("_cli_smoke.csv") for p in csv_files)
    assert any(p.name.endswith("_cli_smoke_summary.csv") for p in csv_files)


def test_config_validation_errors() -> None:
    """Verify invalid ExperimentConfig combinations raise clear ValueErrors."""
    with pytest.raises(ValueError, match="validation_mode"):
        ExperimentConfig(validation_mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="n_splits"):
        ExperimentConfig(validation_mode="kfold", n_splits=1)

    with pytest.raises(ValueError, match="eval_split='val'"):
        ExperimentConfig(validation_mode="single_split", val_size=0.0, eval_split="val")

    with pytest.raises(ValueError, match="n_bins"):
        ExperimentConfig(n_bins_list=(1,))

    with pytest.raises(ValueError, match="learner"):
        ExperimentConfig(learners=("unknown_learner",))


def test_config_deduplicates_seeds() -> None:
    """Verify duplicate seeds are deduplicated while preserving order."""
    cfg = ExperimentConfig(seeds=(42, 7, 42))
    assert cfg.seeds == (42, 7)


def test_zero_data_leakage_vertical_encoder_fit_only_on_fold_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VerticalPositionalEncoder.fit is strictly called on fold X_train only."""
    n_samples = 24
    X = np.column_stack(
        [
            np.arange(n_samples, dtype=np.float64),
            np.linspace(0.0, 10.0, n_samples, dtype=np.float64),
        ]
    )
    y = np.array([0, 1] * (n_samples // 2), dtype=np.int64)
    dataset = TabularDataset(
        name="vert_leak_check",
        uci_id=998,
        X=X,
        y=y,
        feature_names=("id_col", "val_col"),
        class_names=("c0", "c1"),
    )

    fitted_row_sets: list[set[float]] = []
    original_vfit = VerticalPositionalEncoder.fit

    def spy_vfit(
        self: VerticalPositionalEncoder, X_in: np.ndarray
    ) -> VerticalPositionalEncoder:
        arr = np.asarray(X_in, dtype=np.float64)
        fitted_row_sets.append(set(arr[:, 0].tolist()))
        return original_vfit(self, X_in)

    monkeypatch.setattr(VerticalPositionalEncoder, "fit", spy_vfit)

    config = ExperimentConfig(
        datasets=("vert_leak_check",),
        validation_mode="kfold",
        n_splits=3,
        seeds=(42,),
        discretization_strategies=("uniform",),
        encodings=("vertical_tuple", "vertical_flat"),
        vertical_base_precisions=((2, 2), (10, 1)),
        learners=("rpni_dfa",),
        tag="vert_leakage",
        output_dir=tmp_path,
    )
    run_experiments(config, dataset_loader=lambda _: dataset)

    # 3 folds * 2 (base, precision) * 1 discretization * 2 modes = 12 fit calls
    assert len(fitted_row_sets) == 12
    all_ids = set(X[:, 0].tolist())
    for row_ids in fitted_row_sets:
        assert len(row_ids) == 16
        assert row_ids < all_ids
    assert len({frozenset(s) for s in fitted_row_sets}) == 3


def test_horizontal_and_vertical_receive_identical_folds_and_no_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify horizontal and vertical encoders fit on identical per-fold X_train splits."""
    n_samples = 24
    X = np.column_stack(
        [
            np.arange(n_samples, dtype=np.float64),
            np.linspace(0.0, 10.0, n_samples, dtype=np.float64),
        ]
    )
    y = np.array([0, 1] * (n_samples // 2), dtype=np.int64)
    dataset = TabularDataset(
        name="fold_parity_check",
        uci_id=997,
        X=X,
        y=y,
        feature_names=("id_col", "val_col"),
        class_names=("c0", "c1"),
    )

    horiz_folds: list[frozenset[float]] = []
    vert_folds: list[frozenset[float]] = []
    orig_hfit = BaseEncoder.fit
    orig_vfit = VerticalPositionalEncoder.fit

    def spy_hfit(self: BaseEncoder, X_in: np.ndarray) -> BaseEncoder:
        horiz_folds.append(frozenset(np.asarray(X_in, dtype=np.float64)[:, 0].tolist()))
        return orig_hfit(self, X_in)

    def spy_vfit(
        self: VerticalPositionalEncoder, X_in: np.ndarray
    ) -> VerticalPositionalEncoder:
        vert_folds.append(frozenset(np.asarray(X_in, dtype=np.float64)[:, 0].tolist()))
        return orig_vfit(self, X_in)

    monkeypatch.setattr(BaseEncoder, "fit", spy_hfit)
    monkeypatch.setattr(VerticalPositionalEncoder, "fit", spy_vfit)

    config = ExperimentConfig(
        datasets=("fold_parity_check",),
        validation_mode="kfold",
        n_splits=3,
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("quantile",),
        encodings=("binary", "vertical_tuple"),
        vertical_base_precisions=((2, 2),),
        learners=("rpni_moore",),
        tag="fold_parity",
        output_dir=tmp_path,
    )
    result = run_experiments(config, dataset_loader=lambda _: dataset)

    assert len(horiz_folds) == 3
    assert len(vert_folds) == 3
    # Exact same fold order and exact same training samples per fold
    assert horiz_folds == vert_folds

    # No duplicate configuration rows in per-fold or summary tables
    assert not result.per_fold_df.duplicated(
        subset=[*SUMMARY_GROUP_COLUMNS, "random_seed", "fold_idx"]
    ).any()
    assert not result.summary_df.duplicated(subset=list(SUMMARY_GROUP_COLUMNS)).any()
    for col in ("n_bins", "base", "precision", "alphabet_size"):
        assert str(result.summary_df[col].dtype) == "Int64"


def test_aggregate_summary_preserves_mixed_nullable_int64_horizontal_and_vertical() -> None:
    """Verify groupby(dropna=False) preserves mixed Int64/pd.NA base, precision, and n_bins."""
    base_template: dict[str, object] = {
        "run_id": "exp_mixed",
        "timestamp": "2026-12-23T12:00:00",
        "git_commit": "abc1234",
        "dataset": "synth",
        "validation_mode": "kfold",
        "n_splits": 2,
        "random_seed": 42,
        "feature_order": "original",
        "feature_permutation": "0,1,2",
        "learner": "rpni_moore",
        "hyperparams_json": "{}",
        "n_train_samples": 20,
        "train_conflict_rate": 0.0,
        "train_accuracy": 1.0,
        "train_f1_macro": 1.0,
        "train_rejection_rate": 0.0,
        "n_test_samples": 10,
        "n_accepted": 10,
        "n_rejected": 0,
        "rejection_rate": 0.0,
        "accuracy_majority_fallback": 0.9,
        "f1_macro_majority_fallback": 0.9,
        "accuracy_reject_as_wrong": 0.9,
        "f1_macro_reject_as_wrong": 0.9,
        "accepted_accuracy": 0.9,
        "accepted_f1_macro": 0.9,
        "n_states": 8,
        "n_transitions": 16,
        "max_depth": 3,
        "transition_density": 0.5,
        "description_length": 120.0,
        "is_input_complete": False,
        "train_time_s": 0.01,
        "predict_time_s": 0.001,
    }

    rows = [
        # Horizontal group (n_bins=4, base=NA, precision=NA)
        {
            **base_template,
            "fold_idx": 0,
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "symbolic",
            "base": None,
            "precision": None,
            "alphabet_size": 4,
            "accuracy_reject_as_wrong": 0.80,
        },
        {
            **base_template,
            "fold_idx": 1,
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "symbolic",
            "base": None,
            "precision": None,
            "alphabet_size": 4,
            "accuracy_reject_as_wrong": 0.90,
        },
        # Vertical group (n_bins=NA, base=2, precision=3, discretization="quantile")
        {
            **base_template,
            "fold_idx": 0,
            "n_bins": None,
            "discretization": "quantile",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 3,
            "alphabet_size": 8,
            "accuracy_reject_as_wrong": 0.92,
        },
        {
            **base_template,
            "fold_idx": 1,
            "n_bins": None,
            "discretization": "quantile",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 3,
            "alphabet_size": 8,
            "accuracy_reject_as_wrong": 0.96,
        },
    ]
    per_fold_df = pd.DataFrame(rows, columns=list(PER_FOLD_COLUMNS))
    for int_col in ("n_bins", "base", "precision", "alphabet_size"):
        per_fold_df[int_col] = pd.array(per_fold_df[int_col], dtype="Int64")

    summary = aggregate_summary(
        per_fold_df,
        run_id="exp_mixed",
        timestamp="2026-12-23T12:00:00",
        git_commit="abc1234",
    )
    assert len(summary) == 2
    for int_col in ("n_bins", "base", "precision", "alphabet_size"):
        assert str(summary[int_col].dtype) == "Int64"

    h_row = summary[summary["encoding"] == "symbolic"].iloc[0]
    assert h_row["n_bins"] == 4
    assert pd.isna(h_row["base"])
    assert pd.isna(h_row["precision"])
    assert h_row["n_runs"] == 2
    assert h_row["n_seeds"] == 1
    assert h_row["accuracy_reject_as_wrong_mean"] == pytest.approx(0.85)

    v_row = summary[summary["encoding"] == "vertical_tuple"].iloc[0]
    assert pd.isna(v_row["n_bins"])
    assert v_row["base"] == 2
    assert v_row["precision"] == 3
    assert v_row["alphabet_size"] == 8
    assert v_row["discretization"] == "quantile"
    assert v_row["n_runs"] == 2
    assert v_row["n_seeds"] == 1
    assert v_row["accuracy_reject_as_wrong_mean"] == pytest.approx(0.94)


def test_two_seeds_collapse_into_one_summary_row_per_configuration(
    tmp_path: Path,
) -> None:
    """Two seeds across 2 folds must produce EXACTLY ONE summary row per
    unique configuration with n_seeds == 2 and n_runs == 4.
    """
    datasets = _make_synthetic_loader()
    config = ExperimentConfig(
        datasets=("synth_bin",),
        validation_mode="kfold",
        n_splits=2,
        seeds=(42, 43),
        n_bins_list=(2,),
        discretization_strategies=("uniform",),
        encodings=("binary", "vertical_tuple"),
        vertical_base_precisions=((2, 1),),
        feature_orders=("original", "mutual_info"),
        alergia_eps=(0.05, 0.5),
        learners=DEFAULT_LEARNERS,
        tag="multi_seed",
        output_dir=tmp_path,
    )
    result = run_experiments(config, dataset_loader=lambda name: datasets[name])
    summary = result.summary_df
    per_fold = result.per_fold_df

    # Unique configurations:
    # - decision_tree_raw (feature_order='original' only): 1
    # - decision_tree_discretized (feature_order='original' only): 1
    # - sequence learners per (feature_order in 2) * (encoding in 2):
    #   rpni_dfa (1) + rpni_moore (1) + alergia (2 eps) = 4 learners -> 2 * 2 * 4 = 16
    # Total unique configurations = 18
    assert len(summary) == 18
    assert len(per_fold) == 18 * 2 * 2  # 2 seeds * 2 folds per config
    assert (summary["n_seeds"] == 2).all()
    assert (summary["n_runs"] == 4).all()
    assert not summary.duplicated(subset=list(SUMMARY_GROUP_COLUMNS)).any()

    # Decision trees must appear strictly with feature_order="original"
    dt_rows = per_fold[
        per_fold["learner"].isin(["decision_tree_raw", "decision_tree_discretized"])
    ]
    assert (dt_rows["feature_order"] == "original").all()

    # Alergia has 2 distinct hyperparams_json values (eps=0.05 and eps=0.5), no random_seed
    alergia_summary = summary[summary["learner"] == "alergia"]
    eps_seen = {
        json.loads(hp)["eps"] for hp in alergia_summary["hyperparams_json"].tolist()
    }
    assert eps_seen == {0.05, 0.5}
    for hp in per_fold["hyperparams_json"]:
        assert "random_seed" not in json.loads(hp)


def test_feature_order_zero_leakage_inside_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compute_feature_order is invoked strictly on fold (X_train, y_train)."""
    n_samples = 24
    X = np.column_stack(
        [
            np.arange(n_samples, dtype=np.float64),
            np.linspace(0.0, 10.0, n_samples, dtype=np.float64),
            np.array([0.0, 5.0] * (n_samples // 2), dtype=np.float64),
        ]
    )
    y = np.array([0, 1] * (n_samples // 2), dtype=np.int64)
    dataset = TabularDataset(
        name="fo_leak",
        uci_id=996,
        X=X,
        y=y,
        feature_names=("id_col", "mid_col", "sep_col"),
        class_names=("c0", "c1"),
    )

    seen_train_sets: list[set[float]] = []

    def spy_fo(
        X_in: np.ndarray,
        y_in: np.ndarray,
        strategy: str = "original",
        random_seed: int = 42,
    ) -> np.ndarray:
        arr = np.asarray(X_in, dtype=np.float64)
        seen_train_sets.append(set(arr[:, 0].tolist()))
        return real_compute_feature_order(
            X_in, y_in, strategy=strategy, random_seed=random_seed  # type: ignore[arg-type]
        )

    monkeypatch.setattr("src.run_experiment.compute_feature_order", spy_fo)

    config = ExperimentConfig(
        datasets=("fo_leak",),
        validation_mode="kfold",
        n_splits=3,
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("uniform",),
        encodings=("binary",),
        feature_orders=("original", "mutual_info", "random"),
        learners=("rpni_moore", "decision_tree_raw", "decision_tree_discretized"),
        tag="fo_leak",
        output_dir=tmp_path,
    )
    result = run_experiments(config, dataset_loader=lambda _: dataset)

    # 3 folds * 3 feature_order strategies = 9 calls; each sees strictly 16 train rows (< 24)
    assert len(seen_train_sets) == 9
    all_ids = set(X[:, 0].tolist())
    for row_ids in seen_train_sets:
        assert len(row_ids) == 16
        assert row_ids < all_ids

    # mutual_info must place sep_col (index 2) first in feature_permutation
    mi_rows = result.per_fold_df[result.per_fold_df["feature_order"] == "mutual_info"]
    assert not mi_rows.empty
    assert all(p.startswith("2,") for p in mi_rows["feature_permutation"].tolist())

    # Decision trees run strictly with feature_order="original"
    dt_rows = result.per_fold_df[
        result.per_fold_df["learner"].isin(
            ["decision_tree_raw", "decision_tree_discretized"]
        )
    ]
    assert (dt_rows["feature_order"] == "original").all()
    assert (dt_rows["feature_permutation"] == "0,1,2").all()


def test_runner_logs_conflict_rate_for_all_discretized_learners_only(
    tmp_path: Path,
) -> None:
    """RPNI, Alergia, and decision_tree_discretized must share the same positive
    train_conflict_rate on colliding discretized training data, while
    decision_tree_raw always logs 0.0.
    """
    # Overlapping classes ensure collisions at n_bins=2
    rng = np.random.default_rng(123)
    X = rng.normal(loc=0.0, scale=1.0, size=(40, 2))
    y = np.array([0, 1] * 20, dtype=np.int64)
    dataset = TabularDataset(
        name="conflict_ds",
        uci_id=995,
        X=X,
        y=y,
        feature_names=("f0", "f1"),
        class_names=("c0", "c1"),
    )
    config = ExperimentConfig(
        datasets=("conflict_ds",),
        validation_mode="single_split",
        test_size=0.25,
        seeds=(42,),
        n_bins_list=(2,),
        discretization_strategies=("uniform",),
        encodings=("binary",),
        learners=DEFAULT_LEARNERS,
        tag="conflict_check",
        output_dir=tmp_path,
    )
    result = run_experiments(config, dataset_loader=lambda _: dataset)
    df = result.per_fold_df

    raw_rate = float(
        df[df["learner"] == "decision_tree_raw"]["train_conflict_rate"].iloc[0]
    )
    assert raw_rate == pytest.approx(0.0)

    disc_rates = {
        lrn: float(df[df["learner"] == lrn]["train_conflict_rate"].iloc[0])
        for lrn in ("rpni_dfa", "rpni_moore", "alergia", "decision_tree_discretized")
    }
    assert all(r > 0.0 for r in disc_rates.values())
    # All four discretized learners operate on identical 2-bin representation -> identical rate
    first_rate = disc_rates["rpni_dfa"]
    for lrn, rate in disc_rates.items():
        assert rate == pytest.approx(first_rate), f"Mismatch for {lrn}"
