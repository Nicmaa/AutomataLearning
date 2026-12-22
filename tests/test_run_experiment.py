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
from src.encoders import BaseEncoder
from src.run_experiment import (
    DEFAULT_DISCRETIZATIONS,
    DEFAULT_ENCODINGS,
    DEFAULT_LEARNERS,
    DEFAULT_N_BINS,
    PER_FOLD_COLUMNS,
    SUMMARY_GROUP_COLUMNS,
    ExperimentConfig,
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
        discretization_strategies=("quantile", "kmeans"),
        encodings=("binary", "gray", "symbolic"),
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

    # 2. Schema completeness
    assert tuple(per_fold_disk.columns) == PER_FOLD_COLUMNS
    for col in SUMMARY_GROUP_COLUMNS:
        assert col in summary_disk.columns
    for expected_summary_col in (
        "n_folds",
        "train_accuracy_mean",
        "train_accuracy_std",
        "train_conflict_rate_mean",
        "accuracy_majority_fallback_mean",
        "accuracy_majority_fallback_std",
        "accuracy_reject_as_wrong_mean",
        "rejection_rate_mean",
        "n_states_mean",
        "transition_density_mean",
        "train_time_s_mean",
        "predict_time_s_mean",
        "is_input_complete_rate",
    ):
        assert expected_summary_col in summary_disk.columns

    # Metadata populated
    assert (per_fold_disk["run_id"] == result.run_id).all()
    assert per_fold_disk["timestamp"].notna().all()
    assert per_fold_disk["git_commit"].notna().all()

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
    # Binary dataset: 2 folds * 1 n_bins * 2 discretizations * 3 encodings = 12 rows
    assert (bin_df["learner"] == "rpni_dfa").sum() == 12

    # 4. Strict deduplication of decision_tree_raw:
    #    exactly 1 row per (dataset, seed, fold) -> 2 rows per dataset (4 total)
    dt_raw = per_fold_disk[per_fold_disk["learner"] == "decision_tree_raw"]
    assert len(dt_raw) == 4
    assert dt_raw["n_bins"].isna().all()
    assert (dt_raw["discretization"] == "none").all()
    assert (dt_raw["encoding"] == "raw").all()
    assert dt_raw["alphabet_size"].isna().all()
    assert dt_raw["transition_density"].isna().all()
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
    assert (dt_disc["encoding"] == "discretized").all()
    assert dt_disc["alphabet_size"].isna().all()
    assert dt_disc["transition_density"].isna().all()
    assert (dt_disc["rejection_rate"] == 0.0).all()
    assert not dt_disc.duplicated(
        subset=["dataset", "random_seed", "fold_idx", "n_bins", "discretization"]
    ).any()

    # 6. Exact total row counts:
    #    synth_bin per fold: 1 (dt_raw) + 2 (dt_disc) + 2*3*3 (seq learners) = 21 -> 42 total
    #    synth_multi per fold: 1 (dt_raw) + 2 (dt_disc) + 2*3*2 (moore+alergia) = 15 -> 30 total
    assert len(bin_df) == 42
    assert len(multi_df) == 30
    assert len(per_fold_disk) == 72

    # Summary must preserve ALL unique configurations (including NaN n_bins/alphabet_size!)
    assert len(summary_disk) == 36
    assert (summary_disk["n_folds"] == 2).all()
    assert (summary_disk["learner"] == "decision_tree_raw").sum() == 2
    assert (summary_disk["learner"] == "decision_tree_discretized").sum() == 4
    assert (
        summary_disk[summary_disk["dataset"] == "synth_multi"]["learner"] == "rpni_dfa"
    ).sum() == 0

    # 7. Verify alphabet_size and valid JSON hyperparams
    seq_rows = per_fold_disk[
        per_fold_disk["learner"].isin(["rpni_dfa", "rpni_moore", "alergia"])
    ]
    assert (seq_rows["alphabet_size"] == 2).all()
    for raw_json in per_fold_disk["hyperparams_json"]:
        parsed = json.loads(raw_json)
        assert isinstance(parsed, dict)

    # 8. Verify summary aggregation matches direct per-fold mean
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
    original_fit = BaseEncoder.fit

    def spy_fit(self: BaseEncoder, X_in: np.ndarray) -> BaseEncoder:
        arr = np.asarray(X_in, dtype=np.float64)
        fitted_row_sets.append(set(arr[:, 0].tolist()))
        return original_fit(self, X_in)

    monkeypatch.setattr(BaseEncoder, "fit", spy_fit)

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
    all_ids = set(X[:, 0].tolist())
    # Every fit call must receive strictly a proper subset (2/3 of 24 = 16 rows), never all 24
    for row_ids in fitted_row_sets:
        assert len(row_ids) == 16
        assert row_ids < all_ids

    # The 3 folds must cover 3 distinct training subsets
    distinct_train_sets = {frozenset(s) for s in fitted_row_sets}
    assert len(distinct_train_sets) == 3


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
    assert default_cfg.n_bins_list == DEFAULT_N_BINS
    assert default_cfg.discretization_strategies == DEFAULT_DISCRETIZATIONS
    assert default_cfg.encodings == DEFAULT_ENCODINGS
    assert default_cfg.learners == DEFAULT_LEARNERS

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
