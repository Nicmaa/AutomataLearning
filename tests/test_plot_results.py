"""Unit tests for src/plot_results.py."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.plot_results import (
    compute_pareto_frontier,
    compute_pooled_std,
    derive_output_prefix,
    generate_all_plots,
    load_summary_csv,
    main,
)


def _read_png_dpi(png_path: Path) -> tuple[float, float] | None:
    """Extract (dpi_x, dpi_y) from the PNG pHYs chunk, if present."""
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "File is not a valid PNG"
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        if chunk_type == b"pHYs":
            ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_data)
            if unit == 1:  # pixels per meter
                return (ppu_x * 0.0254, ppu_y * 0.0254)
        offset += 12 + length
    return None


def _make_sample_summary_df() -> pd.DataFrame:
    """Build a compact synthetic summary DataFrame covering all plot paths."""
    rows = [
        # Banknote: DT raw + automata + DT discretized
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "none",
            "encoding": "raw",
            "learner": "decision_tree_raw",
            "n_states_mean": 50.0,
            "accuracy_reject_as_wrong_mean": 0.98,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": 2,
            "discretization": "quantile",
            "encoding": "binary",
            "learner": "rpni_dfa",
            "n_states_mean": 5.0,
            "accuracy_reject_as_wrong_mean": 0.87,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "gray",
            "learner": "rpni_moore",
            "n_states_mean": 12.0,
            "accuracy_reject_as_wrong_mean": 0.96,
            "accuracy_reject_as_wrong_std": 0.015,
            "rejection_rate_mean": 0.002,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": 8,
            "discretization": "kmeans",
            "encoding": "symbolic",
            "learner": "alergia",
            "n_states_mean": 30.0,
            "accuracy_reject_as_wrong_mean": 0.94,
            "accuracy_reject_as_wrong_std": 0.025,
            "rejection_rate_mean": 0.01,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "discretized",
            "learner": "decision_tree_discretized",
            "n_states_mean": 45.0,
            "accuracy_reject_as_wrong_mean": 0.975,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        # Iris: subset of learners (no rpni_dfa)
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": np.nan,
            "discretization": "none",
            "encoding": "raw",
            "learner": "decision_tree_raw",
            "n_states_mean": 14.0,
            "accuracy_reject_as_wrong_mean": 0.95,
            "accuracy_reject_as_wrong_std": 0.03,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": 2,
            "discretization": "quantile",
            "encoding": "binary",
            "learner": "rpni_moore",
            "n_states_mean": 5.0,
            "accuracy_reject_as_wrong_mean": 0.84,
            "accuracy_reject_as_wrong_std": 0.05,
            "rejection_rate_mean": 0.005,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "gray",
            "learner": "rpni_moore",
            "n_states_mean": 10.0,
            "accuracy_reject_as_wrong_mean": 0.92,
            "accuracy_reject_as_wrong_std": 0.04,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": 8,
            "discretization": "kmeans",
            "encoding": "symbolic",
            "learner": "alergia",
            "n_states_mean": 25.0,
            "accuracy_reject_as_wrong_mean": 0.80,
            "accuracy_reject_as_wrong_std": 0.08,
            "rejection_rate_mean": 0.12,
        },
    ]
    return pd.DataFrame(rows)


def test_compute_pareto_frontier_basic_and_ties() -> None:
    df = pd.DataFrame(
        {
            "n_states_mean": [5.0, 5.0, 10.0, 12.0, 20.0, 15.0],
            "accuracy_reject_as_wrong_mean": [0.80, 0.85, 0.84, 0.90, 0.88, 0.95],
        }
    )
    frontier = compute_pareto_frontier(df)
    assert frontier["n_states_mean"].tolist() == [5.0, 12.0, 15.0]
    assert frontier["accuracy_reject_as_wrong_mean"].tolist() == [0.85, 0.90, 0.95]


def test_compute_pareto_frontier_never_descends_after_peak() -> None:
    """Verify dominated points after the peak (Banknote-like cluster) are excluded."""
    df = pd.DataFrame(
        {
            "n_states_mean": [5.0, 9.6, 12.4, 13.4, 13.4, 13.8, 14.0, 15.4, 38.0],
            "accuracy_reject_as_wrong_mean": [
                0.875,
                0.974,
                0.977,
                0.988,
                0.988,
                0.975,
                0.981,
                0.973,
                0.985,
            ],
        }
    )
    frontier = compute_pareto_frontier(df)
    states = frontier["n_states_mean"].to_numpy()
    accs = frontier["accuracy_reject_as_wrong_mean"].to_numpy()

    assert states.tolist() == [5.0, 9.6, 12.4, 13.4]
    assert accs.tolist() == [0.875, 0.974, 0.977, 0.988]
    # Strictly increasing in both complexity and accuracy (no downward step).
    assert np.all(np.diff(states) > 0)
    assert np.all(np.diff(accs) > 0)


def test_compute_pareto_frontier_duplicate_index_and_non_finite() -> None:
    """Verify duplicate DataFrame index labels never pull dominated rows into the frontier."""
    df = pd.DataFrame(
        {
            "n_states_mean": [5.0, 10.0, 12.0, np.nan, np.inf],
            "accuracy_reject_as_wrong_mean": [0.90, 0.85, 0.95, 0.99, 0.99],
        },
        index=[0, 0, 1, 2, 3],
    )
    frontier = compute_pareto_frontier(df)
    assert frontier["n_states_mean"].tolist() == [5.0, 12.0]
    assert frontier["accuracy_reject_as_wrong_mean"].tolist() == [0.90, 0.95]


def test_compute_pareto_frontier_empty() -> None:
    empty = pd.DataFrame(
        columns=["n_states_mean", "accuracy_reject_as_wrong_mean"]
    )
    frontier = compute_pareto_frontier(empty)
    assert frontier.empty


def test_compute_pooled_std_mathematical_identities() -> None:
    # Single configuration reduces exactly to its fold std.
    assert compute_pooled_std(np.array([0.9]), np.array([0.04])) == pytest.approx(0.04)

    # Multiple configurations follow sqrt(mean(std^2) + var(means, ddof=0)).
    means = np.array([0.8, 0.9])
    stds = np.array([0.03, 0.05])
    expected = float(np.sqrt(0.5 * (0.03**2 + 0.05**2) + 0.05**2))
    assert compute_pooled_std(means, stds) == pytest.approx(expected)

    # Empty input returns 0.0.
    assert compute_pooled_std(np.array([]), np.array([])) == 0.0


def test_compute_pooled_std_with_counts_matches_exact_fold_std() -> None:
    """Verify counts-aware pooled std reproduces exact ddof=1 std over all raw folds."""
    groups = [
        np.array([0.86, 0.88, 0.85, 0.90, 0.87]),
        np.array([0.91, 0.93, 0.89, 0.92, 0.95]),
        np.array([0.78, 0.82, 0.80, 0.79, 0.81]),
    ]
    means = np.array([g.mean() for g in groups])
    stds = np.array([g.std(ddof=1) for g in groups])
    counts = np.array([len(g) for g in groups], dtype=float)
    exact_raw_std = float(np.concatenate(groups).std(ddof=1))

    assert compute_pooled_std(means, stds, counts=counts) == pytest.approx(
        exact_raw_std, rel=1e-12
    )
    # Single group reduces exactly to its fold std.
    assert compute_pooled_std(means[:1], stds[:1], counts=counts[:1]) == pytest.approx(
        stds[0], rel=1e-12
    )
    # Single-split configs (n_folds=1, std=NaN) reduce to ddof=1 std across config means.
    single_means = np.array([0.8, 0.9, 0.85])
    single_stds = np.array([np.nan, np.nan, np.nan])
    single_counts = np.array([1.0, 1.0, 1.0])
    assert compute_pooled_std(
        single_means, single_stds, counts=single_counts
    ) == pytest.approx(float(np.std(single_means, ddof=1)), rel=1e-12)
    # Single point with n_folds=1 returns 0.0.
    assert compute_pooled_std(
        np.array([0.8]), np.array([np.nan]), counts=np.array([1.0])
    ) == 0.0


def test_derive_output_prefix() -> None:
    df_single = pd.DataFrame({"run_id": ["exp_2026_demo", "exp_2026_demo"]})
    assert derive_output_prefix(df_single, Path("foo_summary.csv")) == "exp_2026_demo"

    df_multi = pd.DataFrame({"run_id": ["run_a", "run_b"]})
    assert derive_output_prefix(df_multi, Path("results/my_exp_summary.csv")) == "my_exp"


def test_load_summary_csv_validation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_summary_csv(tmp_path / "missing_summary.csv")

    bad_csv = tmp_path / "bad_summary.csv"
    pd.DataFrame({"dataset": ["iris"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_summary_csv(bad_csv)


def test_generate_all_plots_and_cli(tmp_path: Path) -> None:
    summary_csv = tmp_path / "exp_test_001_summary.csv"
    _make_sample_summary_df().to_csv(summary_csv, index=False)
    outdir = tmp_path / "plots"

    exit_code = main(["--input", str(summary_csv), "--outdir", str(outdir), "--quiet"])
    assert exit_code == 0

    expected_files = [
        outdir / "exp_test_001_pareto_complexity_accuracy.png",
        outdir / "exp_test_001_encoding_comparison.png",
        outdir / "exp_test_001_n_bins_effect.png",
    ]
    for path in expected_files:
        assert path.is_file()
        assert path.stat().st_size > 1024
        dpi = _read_png_dpi(path)
        assert dpi is not None
        assert dpi[0] == pytest.approx(300.0, abs=1.0)
        assert dpi[1] == pytest.approx(300.0, abs=1.0)


def test_generate_all_plots_single_dataset(tmp_path: Path) -> None:
    df = _make_sample_summary_df()
    df_iris = df[df["dataset"] == "iris"].copy()
    summary_csv = tmp_path / "iris_only_summary.csv"
    df_iris.to_csv(summary_csv, index=False)

    outputs = generate_all_plots(summary_csv, outdir=tmp_path / "out_iris")
    assert set(outputs.keys()) == {"pareto", "encoding", "n_bins"}
    for path in outputs.values():
        assert path.is_file()
