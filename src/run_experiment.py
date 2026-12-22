"""Controlled experiment runner for passive automata learning on tabular data.

Executes a reproducible, leakage-free experimental grid comparing passive
automata learners (RPNI-DFA, RPNI-Moore, Alergia) against DecisionTree
baselines (discretized and raw) across datasets, validation folds,
discretization strategies, bin counts, and string encodings.

All encoders are fitted strictly on ``X_train`` inside each fold/split.
DecisionTree baselines are deduplicated across irrelevant grid dimensions
(``decision_tree_raw`` once per fold; ``decision_tree_discretized`` once per
``(fold, n_bins, discretization)``). Results are persisted to non-overwriting
per-fold and aggregated summary CSV files under ``results/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from src.datasets import (
    DatasetSplit,
    TabularDataset,
    load_uci_dataset,
    stratified_kfold_splits,
    stratified_split,
)
from src.encoders import (
    VALID_STRATEGIES,
    BaseEncoder,
    DiscretizationStrategy,
    create_encoder,
)
from src.learners import (
    BaseLearner,
    InputCompleteness,
    RPNIAlgorithm,
    TreeCriterion,
    create_learner,
)
from src.metrics import (
    compute_majority_class,
    evaluate_predictions,
    evaluate_train_predictions,
)

logger = logging.getLogger(__name__)

ValidationMode = Literal["kfold", "single_split"]
EvalSplit = Literal["test", "val"]

DEFAULT_DATASETS: Final[tuple[str, ...]] = ("banknote", "iris")
DEFAULT_N_BINS: Final[tuple[int, ...]] = (2, 4, 8)
DEFAULT_DISCRETIZATIONS: Final[tuple[DiscretizationStrategy, ...]] = (
    "quantile",
    "kmeans",
)
DEFAULT_ENCODINGS: Final[tuple[str, ...]] = ("binary", "gray", "symbolic")
DEFAULT_LEARNERS: Final[tuple[str, ...]] = (
    "rpni_dfa",
    "rpni_moore",
    "alergia",
    "decision_tree_discretized",
    "decision_tree_raw",
)

VALID_ENCODINGS: Final[frozenset[str]] = frozenset({"binary", "gray", "symbolic"})
VALID_LEARNERS: Final[frozenset[str]] = frozenset(DEFAULT_LEARNERS)
SEQUENCE_LEARNERS: Final[frozenset[str]] = frozenset(
    {"rpni_dfa", "rpni_moore", "alergia"}
)

PER_FOLD_COLUMNS: Final[tuple[str, ...]] = (
    # Run Metadata
    "run_id",
    "timestamp",
    "git_commit",
    # Configuration
    "dataset",
    "validation_mode",
    "n_splits",
    "fold_idx",
    "random_seed",
    "n_bins",
    "discretization",
    "encoding",
    "alphabet_size",
    "learner",
    "hyperparams_json",
    # Train Performance
    "n_train_samples",
    "train_conflict_rate",
    "train_accuracy",
    "train_f1_macro",
    "train_rejection_rate",
    # Test Performance
    "n_test_samples",
    "n_accepted",
    "n_rejected",
    "rejection_rate",
    "accuracy_majority_fallback",
    "f1_macro_majority_fallback",
    "accuracy_reject_as_wrong",
    "f1_macro_reject_as_wrong",
    "accepted_accuracy",
    "accepted_f1_macro",
    # Structural Metrics
    "n_states",
    "n_transitions",
    "max_depth",
    "transition_density",
    "is_input_complete",
    # Timings
    "train_time_s",
    "predict_time_s",
)

SUMMARY_GROUP_COLUMNS: Final[tuple[str, ...]] = (
    "dataset",
    "validation_mode",
    "n_splits",
    "random_seed",
    "n_bins",
    "discretization",
    "encoding",
    "alphabet_size",
    "learner",
    "hyperparams_json",
)

SUMMARY_NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    # Train Performance
    "n_train_samples",
    "train_conflict_rate",
    "train_accuracy",
    "train_f1_macro",
    "train_rejection_rate",
    # Test Performance
    "n_test_samples",
    "n_accepted",
    "n_rejected",
    "rejection_rate",
    "accuracy_majority_fallback",
    "f1_macro_majority_fallback",
    "accuracy_reject_as_wrong",
    "f1_macro_reject_as_wrong",
    "accepted_accuracy",
    "accepted_f1_macro",
    # Structural Metrics
    "n_states",
    "n_transitions",
    "max_depth",
    "transition_density",
    # Timings
    "train_time_s",
    "predict_time_s",
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Structured configuration for a controlled experimental grid."""

    datasets: tuple[str, ...] = DEFAULT_DATASETS
    validation_mode: ValidationMode = "kfold"
    n_splits: int = 5
    test_size: float = 0.2
    val_size: float = 0.0
    eval_split: EvalSplit = "test"
    seeds: tuple[int, ...] = (42,)
    n_bins_list: tuple[int, ...] = DEFAULT_N_BINS
    discretization_strategies: tuple[DiscretizationStrategy, ...] = (
        DEFAULT_DISCRETIZATIONS
    )
    encodings: tuple[str, ...] = DEFAULT_ENCODINGS
    learners: tuple[str, ...] = DEFAULT_LEARNERS
    tag: str = "baseline"
    output_dir: Path = Path("results")
    # Learner-specific hyperparameters
    rpni_algorithm: RPNIAlgorithm = "gsm"
    rpni_input_completeness: InputCompleteness = None
    alergia_eps: float | Literal["auto"] = 0.05
    alergia_use_class_priors: bool = True
    dt_max_depth: int | None = None
    dt_min_samples_leaf: int = 1
    dt_min_samples_split: int = 2
    dt_criterion: TreeCriterion = "gini"

    def __post_init__(self) -> None:
        if not self.datasets:
            raise ValueError("datasets must contain at least one dataset name.")
        if self.validation_mode not in ("kfold", "single_split"):
            raise ValueError(
                f"Invalid validation_mode {self.validation_mode!r}. "
                "Expected 'kfold' or 'single_split'."
            )
        if self.validation_mode == "kfold" and (
            isinstance(self.n_splits, bool) or self.n_splits < 2
        ):
            raise ValueError(
                f"n_splits must be an integer >= 2 for kfold mode, got {self.n_splits!r}."
            )
        if self.eval_split not in ("test", "val"):
            raise ValueError(
                f"Invalid eval_split {self.eval_split!r}. Expected 'test' or 'val'."
            )
        if self.eval_split == "val" and (
            self.validation_mode != "single_split" or self.val_size <= 0.0
        ):
            raise ValueError(
                "eval_split='val' requires validation_mode='single_split' and val_size > 0."
            )
        if not self.seeds:
            raise ValueError("seeds must contain at least one integer seed.")
        for seed in self.seeds:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(
                    f"All seeds must be integers, got {type(seed).__name__}."
                )

        # Deduplicate grid entries while preserving order
        datasets_clean = tuple(dict.fromkeys(d.strip().lower() for d in self.datasets))
        n_bins_clean = tuple(dict.fromkeys(self.n_bins_list))
        for n_bins in n_bins_clean:
            if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
                raise ValueError(f"All n_bins must be integers >= 2, got {n_bins!r}.")

        strategies_clean = tuple(
            dict.fromkeys(s.strip().lower() for s in self.discretization_strategies)
        )
        for strat in strategies_clean:
            if strat not in VALID_STRATEGIES:
                raise ValueError(
                    f"Invalid discretization strategy {strat!r}. "
                    f"Must be one of {sorted(VALID_STRATEGIES)}."
                )

        normalized_encodings: list[str] = []
        for enc in self.encodings:
            norm = enc.strip().lower().replace("-", "_")
            if norm == "gray_code":
                norm = "gray"
            if norm not in VALID_ENCODINGS:
                raise ValueError(
                    f"Invalid encoding {enc!r}. Must be one of {sorted(VALID_ENCODINGS)}."
                )
            if norm not in normalized_encodings:
                normalized_encodings.append(norm)

        normalized_learners: list[str] = []
        for learner_name in self.learners:
            norm = learner_name.strip().lower().replace("-", "_").replace(" ", "_")
            if norm not in VALID_LEARNERS:
                raise ValueError(
                    f"Invalid learner {learner_name!r}. "
                    f"Must be one of {sorted(VALID_LEARNERS)}."
                )
            if norm not in normalized_learners:
                normalized_learners.append(norm)
        if not normalized_learners:
            raise ValueError("learners must contain at least one learner name.")

        has_discretized_learners = any(
            name != "decision_tree_raw" for name in normalized_learners
        )
        if has_discretized_learners and (not n_bins_clean or not strategies_clean):
            raise ValueError(
                "n_bins_list and discretization_strategies must be non-empty when "
                "running discretized or sequence learners."
            )
        if any(name in SEQUENCE_LEARNERS for name in normalized_learners) and not normalized_encodings:
            raise ValueError(
                "encodings must be non-empty when running sequence learners."
            )

        object.__setattr__(self, "datasets", datasets_clean)
        object.__setattr__(self, "n_bins_list", n_bins_clean)
        object.__setattr__(self, "discretization_strategies", strategies_clean)
        object.__setattr__(self, "encodings", tuple(normalized_encodings))
        object.__setattr__(self, "learners", tuple(normalized_learners))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


@dataclass(frozen=True)
class ExperimentResult:
    """Outputs produced by a completed experiment run."""

    run_id: str
    per_fold_path: Path
    summary_path: Path
    per_fold_df: pd.DataFrame
    summary_df: pd.DataFrame
    skipped_combinations: tuple[str, ...]


def get_git_commit_hash(repo_dir: Path | None = None) -> str:
    """Return short git HEAD commit hash (with ``-dirty`` if uncommitted changes exist).

    Falls back to ``"unknown"`` when git is unavailable or outside a git repository.
    """
    cwd = repo_dir if repo_dir is not None else Path(__file__).resolve().parent.parent
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if rev.returncode != 0:
            return "unknown"
        commit = rev.stdout.strip()
        if not commit:
            return "unknown"

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if status.returncode == 0 and status.stdout.strip():
            return f"{commit}-dirty"
        return commit
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sanitize_tag(tag: str) -> str:
    """Sanitize a run tag for safe, readable filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", tag.strip()).strip("_")
    return cleaned if cleaned else "baseline"


def allocate_output_paths(
    output_dir: Path,
    tag: str,
    now: datetime | None = None,
) -> tuple[str, Path, Path]:
    """Allocate non-overwriting per-fold and summary CSV paths in ``output_dir``.

    Appends a progressive suffix ``_01``, ``_02``, ... if a filename collision
    occurs within the same second.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = now if now is not None else datetime.now()
    sanitized_tag = _sanitize_tag(tag)
    base_stem = f"exp_{dt.strftime('%Y%m%d_%H%M%S')}_{sanitized_tag}"

    candidate = base_stem
    suffix = 1
    while (output_dir / f"{candidate}.csv").exists() or (
        output_dir / f"{candidate}_summary.csv"
    ).exists():
        candidate = f"{base_stem}_{suffix:02d}"
        suffix += 1

    per_fold_path = output_dir / f"{candidate}.csv"
    summary_path = output_dir / f"{candidate}_summary.csv"
    return candidate, per_fold_path, summary_path


def _instantiate_learner(
    learner_name: str,
    config: ExperimentConfig,
    *,
    random_seed: int,
    alphabet_size: int | None,
) -> BaseLearner:
    """Build a learner instance with configured hyperparameters."""
    if learner_name in ("rpni_dfa", "rpni_moore"):
        return create_learner(
            learner_name,
            alphabet_size=alphabet_size,
            algorithm=config.rpni_algorithm,
            input_completeness=config.rpni_input_completeness,
            random_seed=random_seed,
        )
    if learner_name == "alergia":
        return create_learner(
            learner_name,
            alphabet_size=alphabet_size,
            eps=config.alergia_eps,
            use_class_priors=config.alergia_use_class_priors,
            random_seed=random_seed,
        )
    if learner_name in ("decision_tree_discretized", "decision_tree_raw"):
        return create_learner(
            learner_name,
            max_depth=config.dt_max_depth,
            min_samples_leaf=config.dt_min_samples_leaf,
            min_samples_split=config.dt_min_samples_split,
            criterion=config.dt_criterion,
            random_seed=random_seed,
        )
    raise ValueError(f"Unsupported learner {learner_name!r}.")


def _generate_splits(
    dataset: TabularDataset,
    config: ExperimentConfig,
    random_seed: int,
) -> tuple[list[DatasetSplit], int]:
    """Generate stratified splits according to ``config.validation_mode``."""
    if config.validation_mode == "kfold":
        folds = stratified_kfold_splits(
            dataset,
            n_splits=config.n_splits,
            random_seed=random_seed,
        )
        return folds, config.n_splits

    split = stratified_split(
        dataset,
        test_size=config.test_size,
        val_size=config.val_size,
        random_seed=random_seed,
    )
    return [split], 1


def _select_eval_split(
    split: DatasetSplit,
    eval_split: EvalSplit,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the evaluation feature/target arrays for a split."""
    if eval_split == "val":
        if split.X_val is None or split.y_val is None:
            raise ValueError("Validation split requested but X_val/y_val is None.")
        return split.X_val, split.y_val
    return split.X_test, split.y_test


def _fit_evaluate_record(
    *,
    learner: BaseLearner,
    X_train_rep: Any,
    y_train: np.ndarray,
    X_eval_rep: Any,
    y_eval: np.ndarray,
    classes: Sequence[int],
    majority_class: int,
    run_id: str,
    timestamp: str,
    git_commit: str,
    dataset_name: str,
    validation_mode: ValidationMode,
    effective_n_splits: int,
    fold_idx: int,
    random_seed: int,
    n_bins: int | None,
    discretization: str,
    encoding: str,
    alphabet_size: int | None,
) -> dict[str, Any]:
    """Fit a learner, evaluate on train and eval sets, and return one log row."""
    t0 = time.perf_counter()
    learner.fit(X_train_rep, y_train)
    train_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_pred = learner.predict(X_eval_rep)
    predict_time_s = time.perf_counter() - t1

    train_pred = learner.predict(X_train_rep)

    train_metrics = evaluate_train_predictions(
        y_train=y_train,
        prediction=train_pred,
        majority_class=majority_class,
        train_conflict_rate=learner.train_conflict_rate,
        classes=classes,
    )
    test_metrics = evaluate_predictions(
        y_true=y_eval,
        prediction=test_pred,
        majority_class=majority_class,
        classes=classes,
    )
    structural = learner.get_structural_metrics()
    hyperparams_json = json.dumps(learner.get_hyperparams(), sort_keys=True)

    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_commit": git_commit,
        "dataset": dataset_name,
        "validation_mode": validation_mode,
        "n_splits": effective_n_splits,
        "fold_idx": fold_idx,
        "random_seed": random_seed,
        "n_bins": n_bins,
        "discretization": discretization,
        "encoding": encoding,
        "alphabet_size": alphabet_size,
        "learner": learner.name,
        "hyperparams_json": hyperparams_json,
        "n_train_samples": train_metrics.n_train_samples,
        "train_conflict_rate": train_metrics.train_conflict_rate,
        "train_accuracy": train_metrics.train_accuracy,
        "train_f1_macro": train_metrics.train_f1_macro,
        "train_rejection_rate": train_metrics.train_rejection_rate,
        "n_test_samples": test_metrics.n_samples,
        "n_accepted": test_metrics.n_accepted,
        "n_rejected": test_metrics.n_rejected,
        "rejection_rate": test_metrics.rejection_rate,
        "accuracy_majority_fallback": test_metrics.accuracy_majority_fallback,
        "f1_macro_majority_fallback": test_metrics.f1_macro_majority_fallback,
        "accuracy_reject_as_wrong": test_metrics.accuracy_reject_as_wrong,
        "f1_macro_reject_as_wrong": test_metrics.f1_macro_reject_as_wrong,
        "accepted_accuracy": test_metrics.accepted_accuracy,
        "accepted_f1_macro": test_metrics.accepted_f1_macro,
        "n_states": structural.n_states,
        "n_transitions": structural.n_transitions,
        "max_depth": structural.max_depth,
        "transition_density": structural.transition_density,
        "is_input_complete": structural.is_input_complete,
        "train_time_s": train_time_s,
        "predict_time_s": predict_time_s,
    }


def aggregate_summary(
    per_fold_df: pd.DataFrame,
    *,
    run_id: str,
    timestamp: str,
    git_commit: str,
) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean and std per unique configuration.

    Uses ``dropna=False`` when grouping so configurations with ``None``/``NaN``
    values in ``n_bins`` or ``alphabet_size`` (such as DecisionTree baselines)
    are preserved.
    """
    summary_columns: list[str] = [
        "run_id",
        "timestamp",
        "git_commit",
        *SUMMARY_GROUP_COLUMNS,
        "n_folds",
    ]
    for col in SUMMARY_NUMERIC_COLUMNS:
        summary_columns.extend((f"{col}_mean", f"{col}_std"))
    summary_columns.append("is_input_complete_rate")

    if per_fold_df.empty:
        return pd.DataFrame(columns=summary_columns)

    rows: list[dict[str, Any]] = []
    grouped = per_fold_df.groupby(
        list(SUMMARY_GROUP_COLUMNS),
        dropna=False,
        sort=False,
    )

    for group_keys, group_df in grouped:
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        row: dict[str, Any] = {
            "run_id": run_id,
            "timestamp": timestamp,
            "git_commit": git_commit,
        }
        for col_name, key_val in zip(SUMMARY_GROUP_COLUMNS, group_keys, strict=True):
            row[col_name] = None if pd.isna(key_val) else key_val
        row["n_folds"] = len(group_df)

        for col in SUMMARY_NUMERIC_COLUMNS:
            series = pd.to_numeric(group_df[col], errors="coerce")
            row[f"{col}_mean"] = (
                float("nan") if series.isna().all() else float(series.mean())
            )
            row[f"{col}_std"] = (
                float("nan")
                if series.count() < 2
                else float(series.std(ddof=1))
            )

        complete_series = group_df["is_input_complete"].dropna()
        row["is_input_complete_rate"] = (
            float("nan")
            if complete_series.empty
            else float(complete_series.astype(float).mean())
        )
        rows.append(row)

    summary_df = pd.DataFrame(rows, columns=summary_columns)
    for int_col in ("n_bins", "alphabet_size"):
        summary_df[int_col] = pd.array(summary_df[int_col], dtype="Int64")
    return summary_df


def run_experiments(
    config: ExperimentConfig,
    *,
    dataset_loader: Callable[[str], TabularDataset] | None = None,
) -> ExperimentResult:
    """Execute the configured experimental grid and persist CSV logs.

    Args:
        config: Full experimental grid and hyperparameter configuration.
        dataset_loader: Optional callable resolving a dataset name to a
            ``TabularDataset`` (defaults to ``load_uci_dataset``).

    Returns:
        ``ExperimentResult`` containing paths and DataFrames for both outputs.
    """
    loader = load_uci_dataset if dataset_loader is None else dataset_loader
    now = datetime.now()
    timestamp = now.isoformat(timespec="seconds")
    git_commit = get_git_commit_hash()
    run_id, per_fold_path, summary_path = allocate_output_paths(
        output_dir=config.output_dir,
        tag=config.tag,
        now=now,
    )

    logger.info(
        "Starting experiment run_id=%s (git_commit=%s, mode=%s, datasets=%s)",
        run_id,
        git_commit,
        config.validation_mode,
        list(config.datasets),
    )

    rows: list[dict[str, Any]] = []
    skipped_combinations: list[str] = []

    run_dt_raw = "decision_tree_raw" in config.learners
    run_dt_disc = "decision_tree_discretized" in config.learners
    seq_learners = tuple(name for name in config.learners if name in SEQUENCE_LEARNERS)

    for dataset_name in config.datasets:
        dataset = loader(dataset_name)
        classes = sorted(set(dataset.y.tolist()))
        n_classes = len(classes)
        logger.info(
            "Loaded dataset=%r (n_samples=%d, n_features=%d, n_classes=%d)",
            dataset.name,
            dataset.X.shape[0],
            dataset.X.shape[1],
            n_classes,
        )

        # Determine eligible sequence learners for this dataset (controlled skip)
        eligible_seq_learners: list[str] = []
        for learner_name in seq_learners:
            probe = _instantiate_learner(
                learner_name,
                config,
                random_seed=config.seeds[0],
                alphabet_size=None,
            )
            if not probe.supports_multiclass and n_classes != 2:
                reason = (
                    f"Skipping learner {learner_name!r} on dataset {dataset.name!r}: "
                    f"supports binary classification only (dataset has {n_classes} classes)."
                )
                logger.info(reason)
                skipped_combinations.append(f"{dataset.name}:{learner_name}")
            else:
                eligible_seq_learners.append(learner_name)

        for seed in config.seeds:
            splits, effective_n_splits = _generate_splits(dataset, config, seed)

            for fold_idx, split in enumerate(splits):
                X_eval, y_eval = _select_eval_split(split, config.eval_split)
                majority_class = compute_majority_class(split.y_train)

                # 1. Deduplicated baseline: decision_tree_raw (once per dataset, seed, fold)
                if run_dt_raw:
                    dt_raw = _instantiate_learner(
                        "decision_tree_raw",
                        config,
                        random_seed=seed,
                        alphabet_size=None,
                    )
                    rows.append(
                        _fit_evaluate_record(
                            learner=dt_raw,
                            X_train_rep=split.X_train,
                            y_train=split.y_train,
                            X_eval_rep=X_eval,
                            y_eval=y_eval,
                            classes=classes,
                            majority_class=majority_class,
                            run_id=run_id,
                            timestamp=timestamp,
                            git_commit=git_commit,
                            dataset_name=dataset.name,
                            validation_mode=config.validation_mode,
                            effective_n_splits=effective_n_splits,
                            fold_idx=fold_idx,
                            random_seed=seed,
                            n_bins=None,
                            discretization="none",
                            encoding="raw",
                            alphabet_size=None,
                        )
                    )

                if not run_dt_disc and not eligible_seq_learners:
                    continue

                # 2. Discretization grid inside each fold (ZERO data leakage)
                for n_bins in config.n_bins_list:
                    for discretization in config.discretization_strategies:
                        discretizing_encoder: BaseEncoder | None = None

                        # 2a. Sequence learners across encodings
                        if eligible_seq_learners:
                            for encoding in config.encodings:
                                encoder = create_encoder(
                                    encoding=encoding,
                                    n_bins=n_bins,
                                    strategy=discretization,
                                    random_seed=seed,
                                )
                                # Strictly fit ONLY on X_train inside this fold
                                encoder.fit(split.X_train)
                                if discretizing_encoder is None:
                                    discretizing_encoder = encoder

                                X_train_seq = encoder.transform_sequences(split.X_train)
                                X_eval_seq = encoder.transform_sequences(X_eval)

                                for learner_name in eligible_seq_learners:
                                    learner = _instantiate_learner(
                                        learner_name,
                                        config,
                                        random_seed=seed,
                                        alphabet_size=encoder.alphabet_size,
                                    )
                                    rows.append(
                                        _fit_evaluate_record(
                                            learner=learner,
                                            X_train_rep=X_train_seq,
                                            y_train=split.y_train,
                                            X_eval_rep=X_eval_seq,
                                            y_eval=y_eval,
                                            classes=classes,
                                            majority_class=majority_class,
                                            run_id=run_id,
                                            timestamp=timestamp,
                                            git_commit=git_commit,
                                            dataset_name=dataset.name,
                                            validation_mode=config.validation_mode,
                                            effective_n_splits=effective_n_splits,
                                            fold_idx=fold_idx,
                                            random_seed=seed,
                                            n_bins=n_bins,
                                            discretization=discretization,
                                            encoding=encoding,
                                            alphabet_size=encoder.alphabet_size,
                                        )
                                    )

                        # 2b. Deduplicated baseline: decision_tree_discretized
                        #     (once per dataset, seed, fold, n_bins, discretization)
                        if run_dt_disc:
                            if discretizing_encoder is None:
                                discretizing_encoder = create_encoder(
                                    encoding="binary",
                                    n_bins=n_bins,
                                    strategy=discretization,
                                    random_seed=seed,
                                )
                                discretizing_encoder.fit(split.X_train)

                            X_train_disc = discretizing_encoder.discretize(
                                split.X_train
                            )
                            X_eval_disc = discretizing_encoder.discretize(X_eval)

                            dt_disc = _instantiate_learner(
                                "decision_tree_discretized",
                                config,
                                random_seed=seed,
                                alphabet_size=None,
                            )
                            rows.append(
                                _fit_evaluate_record(
                                    learner=dt_disc,
                                    X_train_rep=X_train_disc,
                                    y_train=split.y_train,
                                    X_eval_rep=X_eval_disc,
                                    y_eval=y_eval,
                                    classes=classes,
                                    majority_class=majority_class,
                                    run_id=run_id,
                                    timestamp=timestamp,
                                    git_commit=git_commit,
                                    dataset_name=dataset.name,
                                    validation_mode=config.validation_mode,
                                    effective_n_splits=effective_n_splits,
                                    fold_idx=fold_idx,
                                    random_seed=seed,
                                    n_bins=n_bins,
                                    discretization=discretization,
                                    encoding="discretized",
                                    alphabet_size=None,
                                )
                            )

    per_fold_df = pd.DataFrame(rows, columns=list(PER_FOLD_COLUMNS))
    for int_col in ("n_bins", "alphabet_size"):
        per_fold_df[int_col] = pd.array(per_fold_df[int_col], dtype="Int64")
    summary_df = aggregate_summary(
        per_fold_df,
        run_id=run_id,
        timestamp=timestamp,
        git_commit=git_commit,
    )

    per_fold_df.to_csv(per_fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    logger.info(
        "Completed experiment run_id=%s: %d fold rows -> %s; %d summary rows -> %s",
        run_id,
        len(per_fold_df),
        per_fold_path,
        len(summary_df),
        summary_path,
    )

    return ExperimentResult(
        run_id=run_id,
        per_fold_path=per_fold_path,
        summary_path=summary_path,
        per_fold_df=per_fold_df,
        summary_df=summary_df,
        skipped_combinations=tuple(skipped_combinations),
    )


def _parse_alergia_eps(raw_value: str) -> float | Literal["auto"]:
    """Parse ``--alergia-eps`` CLI value into ``'auto'`` or a float."""
    cleaned = raw_value.strip().lower()
    if cleaned == "auto":
        return "auto"
    try:
        return float(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"alergia-eps must be a float or 'auto', got {raw_value!r}."
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``src/run_experiment.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled passive automata learning experiments on tabular "
            "datasets with zero data leakage and structured CSV logging."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Datasets to evaluate (default: banknote iris).",
    )
    parser.add_argument(
        "--validation-mode",
        choices=("kfold", "single_split"),
        default="kfold",
        help="Validation protocol: 'kfold' or 'single_split' (default: kfold).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of stratified folds in kfold mode (default: 5).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test fraction in single_split mode (default: 0.2).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.0,
        help="Validation fraction in single_split mode (default: 0.0).",
    )
    parser.add_argument(
        "--eval-split",
        choices=("test", "val"),
        default="test",
        help="Evaluation split in single_split mode (default: test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed controlling splits, K-Means, and learners (default: 42).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="baseline",
        help="Tag included in output CSV filenames under results/ (default: baseline).",
    )
    parser.add_argument(
        "--n-bins",
        nargs="+",
        type=int,
        default=list(DEFAULT_N_BINS),
        help="Bin counts for discretization grid (default: 2 4 8).",
    )
    parser.add_argument(
        "--discretization",
        nargs="+",
        choices=tuple(sorted(VALID_STRATEGIES)),
        default=list(DEFAULT_DISCRETIZATIONS),
        help="Discretization strategies (default: quantile kmeans).",
    )
    parser.add_argument(
        "--encoding",
        nargs="+",
        choices=("binary", "gray", "symbolic"),
        default=list(DEFAULT_ENCODINGS),
        help="String encodings for automata learners (default: binary gray symbolic).",
    )
    parser.add_argument(
        "--learners",
        nargs="+",
        choices=DEFAULT_LEARNERS,
        default=list(DEFAULT_LEARNERS),
        help="Learners to evaluate (default: all 5 learners).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for output CSV files (default: results).",
    )
    parser.add_argument(
        "--rpni-algorithm",
        choices=("gsm", "classic"),
        default="gsm",
        help="AALpy RPNI algorithm variant (default: gsm).",
    )
    parser.add_argument(
        "--rpni-input-completeness",
        choices=("none", "sink_state", "self_loop"),
        default="none",
        help="AALpy RPNI input_completeness mode (default: none).",
    )
    parser.add_argument(
        "--alergia-eps",
        type=_parse_alergia_eps,
        default=0.05,
        help="Alergia compatibility parameter eps or 'auto' (default: 0.05).",
    )
    parser.add_argument(
        "--alergia-no-class-priors",
        action="store_true",
        help="Disable class priors in Alergia (use MLE instead of MAP).",
    )
    parser.add_argument(
        "--dt-max-depth",
        type=int,
        default=None,
        help="Optional max_depth for DecisionTreeClassifier baselines (default: None).",
    )
    parser.add_argument(
        "--dt-min-samples-leaf",
        type=int,
        default=1,
        help="min_samples_leaf for DecisionTreeClassifier baselines (default: 1).",
    )
    parser.add_argument(
        "--dt-min-samples-split",
        type=int,
        default=2,
        help="min_samples_split for DecisionTreeClassifier baselines (default: 2).",
    )
    parser.add_argument(
        "--dt-criterion",
        choices=("gini", "entropy", "log_loss"),
        default="gini",
        help="Split criterion for DecisionTreeClassifier baselines (default: gini).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console logging to warnings and errors only.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Construct an ``ExperimentConfig`` from parsed CLI arguments."""
    completeness: InputCompleteness = (
        None
        if args.rpni_input_completeness == "none"
        else args.rpni_input_completeness
    )
    return ExperimentConfig(
        datasets=tuple(args.datasets),
        validation_mode=args.validation_mode,
        n_splits=args.n_splits,
        test_size=args.test_size,
        val_size=args.val_size,
        eval_split=args.eval_split,
        seeds=(args.seed,),
        n_bins_list=tuple(args.n_bins),
        discretization_strategies=tuple(args.discretization),
        encodings=tuple(args.encoding),
        learners=tuple(args.learners),
        tag=args.tag,
        output_dir=args.output_dir,
        rpni_algorithm=args.rpni_algorithm,
        rpni_input_completeness=completeness,
        alergia_eps=args.alergia_eps,
        alergia_use_class_priors=not args.alergia_no_class_priors,
        dt_max_depth=args.dt_max_depth,
        dt_min_samples_leaf=args.dt_min_samples_leaf,
        dt_min_samples_split=args.dt_min_samples_split,
        dt_criterion=args.dt_criterion,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running controlled experiments."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = config_from_args(args)
    run_experiments(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
