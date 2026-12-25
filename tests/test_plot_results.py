"""Unit tests for src/plot_results.py."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.plot_results import (
    compute_effective_resolution,
    compute_pareto_frontier,
    compute_pooled_std,
    derive_output_prefix,
    generate_all_plots,
    load_summary_csv,
    main,
    plot_encoding_comparison,
    plot_feature_order_comparison,
    plot_pareto_complexity_accuracy,
    plot_vertical_vs_horizontal,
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


def test_generate_all_plots_with_vertical_rows(tmp_path: Path) -> None:
    """Verify the 4th plot is generated alongside existing 3 plots when vertical rows exist."""
    base_df = _make_sample_summary_df()
    base_df["base"] = np.nan
    base_df["precision"] = np.nan

    vertical_rows = [
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 3,
            "learner": "rpni_dfa",
            "n_states_mean": 14.0,
            "accuracy_reject_as_wrong_mean": 0.91,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.03,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_tuple",
            "base": 10,
            "precision": 2,
            "learner": "rpni_moore",
            "n_states_mean": 40.0,
            "accuracy_reject_as_wrong_mean": 0.45,
            "accuracy_reject_as_wrong_std": 0.04,
            "rejection_rate_mean": 0.50,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_flat",
            "base": 2,
            "precision": 4,
            "learner": "alergia",
            "n_states_mean": 22.0,
            "accuracy_reject_as_wrong_mean": 0.93,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.01,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_flat",
            "base": 10,
            "precision": 2,
            "learner": "rpni_moore",
            "n_states_mean": 28.0,
            "accuracy_reject_as_wrong_mean": 0.78,
            "accuracy_reject_as_wrong_std": 0.03,
            "rejection_rate_mean": 0.14,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 2,
            "learner": "rpni_moore",
            "n_states_mean": 9.0,
            "accuracy_reject_as_wrong_mean": 0.88,
            "accuracy_reject_as_wrong_std": 0.04,
            "rejection_rate_mean": 0.04,
        },
        {
            "run_id": "exp_test_001",
            "dataset": "iris",
            "n_bins": np.nan,
            "discretization": "positional",
            "encoding": "vertical_flat",
            "base": 10,
            "precision": 2,
            "learner": "alergia",
            "n_states_mean": 19.0,
            "accuracy_reject_as_wrong_mean": 0.65,
            "accuracy_reject_as_wrong_std": 0.06,
            "rejection_rate_mean": 0.25,
        },
    ]
    combined = pd.concat([base_df, pd.DataFrame(vertical_rows)], ignore_index=True)
    summary_csv = tmp_path / "exp_test_001_summary.csv"
    combined.to_csv(summary_csv, index=False)

    outdir = tmp_path / "plots_vertical"
    outputs = generate_all_plots(summary_csv, outdir=outdir)
    assert set(outputs.keys()) == {
        "pareto",
        "encoding",
        "n_bins",
        "vertical_vs_horizontal",
    }
    vert_path = outputs["vertical_vs_horizontal"]
    assert vert_path == outdir / "exp_test_001_vertical_vs_horizontal.png"
    for path in outputs.values():
        assert path.is_file()
        assert path.stat().st_size > 1024
        dpi = _read_png_dpi(path)
        assert dpi is not None
        assert dpi[0] == pytest.approx(300.0, abs=1.0)
        assert dpi[1] == pytest.approx(300.0, abs=1.0)


def test_plot_vertical_vs_horizontal_raises_without_vertical_rows(
    tmp_path: Path,
) -> None:
    df = _make_sample_summary_df()
    with pytest.raises(ValueError, match="vertical encodings"):
        plot_vertical_vs_horizontal(df, tmp_path / "out.png")


def test_compute_effective_resolution_horizontal_and_vertical() -> None:
    """Verify L = n_bins for horizontal and L = base**precision for vertical encodings."""
    df = pd.DataFrame(
        {
            "encoding": [
                "binary",
                "gray",
                "symbolic",
                "vertical_tuple",
                "vertical_flat",
                "vertical_tuple",
                "vertical_flat",
                "raw",
            ],
            "n_bins": [2, 4, 8, np.nan, np.nan, np.nan, np.nan, np.nan],
            "base": [np.nan, np.nan, np.nan, 2, 2, 10, 10, np.nan],
            "precision": [np.nan, np.nan, np.nan, 4, 3, 2, 3, np.nan],
        }
    )
    res = compute_effective_resolution(df)
    assert res.iloc[0] == pytest.approx(2.0)
    assert res.iloc[1] == pytest.approx(4.0)
    assert res.iloc[2] == pytest.approx(8.0)
    assert res.iloc[3] == pytest.approx(16.0)
    assert res.iloc[4] == pytest.approx(8.0)
    assert res.iloc[5] == pytest.approx(100.0)
    assert res.iloc[6] == pytest.approx(1000.0)
    assert pd.isna(res.iloc[7])


def test_plot_vertical_vs_horizontal_stratified_panels_no_silent_averaging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Plot 4 stratifies columns by (dataset, discretization) and rows by
    (rpni_moore, distinct alergia eps) with ZERO silent averaging, uses dynamic
    log X ticks, draws DT (Raw) dashed ref, and labels rejection_rate_mean >= 0.10.
    """
    from matplotlib.figure import Figure

    from src import plot_results as pr

    rows = [
        # DT Raw baselines
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "none",
            "encoding": "raw",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "decision_tree_raw",
            "hyperparams_json": "{}",
            "n_states_mean": 54.0,
            "description_length_mean": np.nan,
            "accuracy_reject_as_wrong_mean": 0.983,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_p4",
            "dataset": "iris",
            "n_bins": np.nan,
            "discretization": "none",
            "encoding": "raw",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "decision_tree_raw",
            "hyperparams_json": "{}",
            "n_states_mean": 14.0,
            "description_length_mean": np.nan,
            "accuracy_reject_as_wrong_mean": 0.953,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.0,
        },
        # Banknote uniform & quantile -> must appear as TWO distinct panels (never averaged!)
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "uniform",
            "encoding": "symbolic",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 10.0,
            "description_length_mean": 80.0,
            "accuracy_reject_as_wrong_mean": 0.91,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "symbolic",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 12.0,
            "description_length_mean": 96.0,
            "accuracy_reject_as_wrong_mean": 0.98,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        # Alternative feature_order='mutual_info' must NOT be silently averaged into 'original'
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "symbolic",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "mutual_info",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 12.0,
            "description_length_mean": 96.0,
            "accuracy_reject_as_wrong_mean": 0.50,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        # Vertical uniform & quantile on banknote
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 3,
            "feature_order": "original",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 14.0,
            "description_length_mean": 110.0,
            "accuracy_reject_as_wrong_mean": 0.95,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.01,
        },
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "quantile",
            "encoding": "vertical_flat",
            "base": 2,
            "precision": 4,
            "feature_order": "original",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 20.0,
            "description_length_mean": 140.0,
            "accuracy_reject_as_wrong_mean": 0.92,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.0,
        },
        # Two distinct Alergia eps values -> must produce TWO separate Alergia rows!
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 4,
            "feature_order": "original",
            "learner": "alergia",
            "hyperparams_json": '{"eps": 0.005, "use_class_priors": true}',
            "n_states_mean": 30.0,
            "description_length_mean": 210.0,
            "accuracy_reject_as_wrong_mean": 0.72,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.22,
        },
        {
            "run_id": "exp_p4",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 4,
            "feature_order": "original",
            "learner": "alergia",
            "hyperparams_json": '{"eps": 0.05, "use_class_priors": true}',
            "n_states_mean": 25.0,
            "description_length_mean": 190.0,
            "accuracy_reject_as_wrong_mean": 0.88,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.05,
        },
        # Iris uniform
        {
            "run_id": "exp_p4",
            "dataset": "iris",
            "n_bins": 2,
            "discretization": "uniform",
            "encoding": "binary",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_moore",
            "hyperparams_json": "{}",
            "n_states_mean": 6.0,
            "description_length_mean": 45.0,
            "accuracy_reject_as_wrong_mean": 0.86,
            "accuracy_reject_as_wrong_std": 0.04,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_p4",
            "dataset": "iris",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 4,
            "feature_order": "original",
            "learner": "alergia",
            "hyperparams_json": '{"eps": 0.05, "use_class_priors": true}',
            "n_states_mean": 40.0,
            "description_length_mean": 260.0,
            "accuracy_reject_as_wrong_mean": 0.60,
            "accuracy_reject_as_wrong_std": 0.05,
            "rejection_rate_mean": 0.35,
        },
    ]
    df = pd.DataFrame(rows)

    captured: dict[str, object] = {}
    orig_save = pr._save_figure

    def spy_save(fig: Figure, path: Path) -> None:
        captured["n_axes"] = len(fig.axes)
        captured["xscales"] = [ax.get_xscale() for ax in fig.axes]
        captured["xticks"] = [list(ax.get_xticks()) for ax in fig.axes]
        captured["titles"] = [ax.get_title() for ax in fig.axes]
        captured["ylabels"] = [ax.get_ylabel() for ax in fig.axes]
        captured["texts_per_ax"] = [[t.get_text() for t in ax.texts] for ax in fig.axes]
        # Axis 0: (rpni_moore, banknote, uniform); Axis 1: (rpni_moore, banknote, quantile)
        captured["ax0_lines"] = [
            (list(line.get_xdata()), list(line.get_ydata()), line.get_color())
            for line in fig.axes[0].lines
        ]
        captured["ax1_lines"] = [
            (list(line.get_xdata()), list(line.get_ydata()), line.get_color())
            for line in fig.axes[1].lines
        ]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_save)

    out_path = tmp_path / "vert_vs_horiz.png"
    plot_vertical_vs_horizontal(df, out_path)
    assert out_path.is_file()

    # 3 rows (rpni_moore, alergia eps=0.005, alergia eps=0.05) x 3 non-empty cols
    # (banknote uniform, banknote quantile, iris uniform) = 9 axes
    assert captured["n_axes"] == 9
    assert captured["xscales"] == ["log"] * 9
    for ticks in captured["xticks"]:  # type: ignore[union-attr]
        assert ticks == [2, 4, 8, 16]

    ylabels = captured["ylabels"]
    assert isinstance(ylabels, list)
    assert "RPNI-Moore" in ylabels[0]
    assert "Alergia (eps=0.005)" in ylabels[3]
    assert "Alergia (eps=0.05)" in ylabels[6]

    # Banknote uniform symbolic n_bins=4 stays exact 0.91 (NOT averaged with quantile 0.98)
    ax0_sym = [
        ys for xs, ys, col in captured["ax0_lines"] if col == "#2A9D8F" and xs == [4.0]  # type: ignore[misc]
    ]
    assert ax0_sym == [[pytest.approx(0.91)]]

    # Banknote quantile symbolic n_bins=4 stays exact 0.98 (NOT averaged with mutual_info 0.50!)
    ax1_sym = [
        ys for xs, ys, col in captured["ax1_lines"] if col == "#2A9D8F" and xs == [4.0]  # type: ignore[misc]
    ]
    assert ax1_sym == [[pytest.approx(0.98)]]

    # Rejection callouts only on points with rejection_rate_mean >= 0.10
    texts_per_ax = captured["texts_per_ax"]
    assert isinstance(texts_per_ax, list)
    assert texts_per_ax[3] == ["rej 22%"]  # alergia eps=0.005, banknote uniform
    assert texts_per_ax[6] == []  # alergia eps=0.05, banknote uniform (rej=0.05 < 0.10)
    assert texts_per_ax[8] == ["rej 35%"]  # alergia eps=0.05, iris uniform


def test_pareto_uses_description_length_neutral_annotations_and_stratifies_discretization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Pareto plot uses description_length_mean (bits), emits neutral
    descriptive annotations for at most 3 key points (Horizontal Pareto,
    Vertical Pareto, DT Discretized) plus a discrete DT Raw reference label,
    never uses 'Best ...' labels, draws dual Horizontal/Vertical frontiers,
    dims non-frontier points to alpha=0.45, and separates discretizations.
    """
    from matplotlib.figure import Figure

    from src import plot_results as pr

    rows = [
        # DT Raw (description_length_mean is NaN -> horizontal reference line + label)
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "none",
            "encoding": "raw",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "decision_tree_raw",
            "n_states_mean": 50.0,
            "description_length_mean": np.nan,
            "accuracy_reject_as_wrong_mean": 0.985,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        # Uniform horizontal & vertical points + 2 DT Discretized points
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": 2,
            "discretization": "uniform",
            "encoding": "binary",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_dfa",
            "n_states_mean": 5.0,
            "description_length_mean": 45.0,
            "accuracy_reject_as_wrong_mean": 0.87,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "uniform",
            "encoding": "symbolic",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_moore",
            "n_states_mean": 12.0,
            "description_length_mean": 140.0,
            "accuracy_reject_as_wrong_mean": 0.96,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 2,
            "feature_order": "original",
            "learner": "rpni_dfa",
            "n_states_mean": 4.0,
            "description_length_mean": 60.0,
            "accuracy_reject_as_wrong_mean": 0.90,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.01,
        },
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 3,
            "feature_order": "original",
            "learner": "rpni_dfa",
            "n_states_mean": 9.0,
            "description_length_mean": 120.0,
            "accuracy_reject_as_wrong_mean": 0.98,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.005,
        },
        # Dominated point -> dimmed to alpha=0.45
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": np.nan,
            "discretization": "uniform",
            "encoding": "vertical_tuple",
            "base": 2,
            "precision": 4,
            "feature_order": "original",
            "learner": "alergia",
            "n_states_mean": 80.0,
            "description_length_mean": 1200.0,
            "accuracy_reject_as_wrong_mean": 0.50,
            "accuracy_reject_as_wrong_std": 0.03,
            "rejection_rate_mean": 0.30,
        },
        # DT Discretized points (L=4 has higher accuracy than L=2 -> L=4 annotated)
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": 2,
            "discretization": "uniform",
            "encoding": "discretized",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "decision_tree_discretized",
            "n_states_mean": 15.0,
            "description_length_mean": 55.0,
            "accuracy_reject_as_wrong_mean": 0.89,
            "accuracy_reject_as_wrong_std": 0.02,
            "rejection_rate_mean": 0.0,
        },
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "uniform",
            "encoding": "discretized",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "decision_tree_discretized",
            "n_states_mean": 30.0,
            "description_length_mean": 95.0,
            "accuracy_reject_as_wrong_mean": 0.975,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
        # Quantile row -> produces a 2nd row panel
        {
            "run_id": "exp_dl",
            "dataset": "banknote",
            "n_bins": 4,
            "discretization": "quantile",
            "encoding": "gray",
            "base": np.nan,
            "precision": np.nan,
            "feature_order": "original",
            "learner": "rpni_moore",
            "n_states_mean": 10.0,
            "description_length_mean": 100.0,
            "accuracy_reject_as_wrong_mean": 0.95,
            "accuracy_reject_as_wrong_std": 0.01,
            "rejection_rate_mean": 0.0,
        },
    ]
    combined = pd.DataFrame(rows)

    captured: dict[str, object] = {}
    orig_save = pr._save_figure

    def spy_save(fig: Figure, path: Path) -> None:
        captured["n_axes"] = len(fig.axes)
        captured["xscale"] = fig.axes[0].get_xscale()
        captured["xlabel"] = fig.axes[-1].get_xlabel()
        captured["ax0_texts"] = [t.get_text() for t in fig.axes[0].texts]
        captured["ax1_texts"] = [t.get_text() for t in fig.axes[1].texts]
        captured["ax0_lines"] = [
            (line.get_linestyle(), line.get_color()) for line in fig.axes[0].lines
        ]
        captured["scatter_alphas"] = [
            col.get_alpha() for col in fig.axes[0].collections
        ]
        legend = fig.legends[0]
        captured["legend_labels"] = [t.get_text() for t in legend.get_texts()]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_save)

    out_path = tmp_path / "pareto_dl.png"
    plot_pareto_complexity_accuracy(combined, out_path)
    assert out_path.is_file()

    # 1. Two rows (uniform, quantile) x 1 dataset = 2 panels, log X-axis in bits
    assert captured["n_axes"] == 2
    assert captured["xscale"] == "log"
    assert "Description Length (bits" in str(captured["xlabel"])

    # 2. Neutral descriptive annotations (<=3 points + DT Raw label) and ZERO 'Best' labels
    ax0_texts = captured["ax0_texts"]
    ax1_texts = captured["ax1_texts"]
    assert isinstance(ax0_texts, list)
    assert isinstance(ax1_texts, list)
    assert all("Best" not in txt for txt in ax0_texts + ax1_texts)
    assert "DT Raw: 98.5%" in ax0_texts
    assert "sym L=4 (96.0%, 140b)" in ax0_texts
    assert "v-tup p=3 (98.0%, 120b)" in ax0_texts
    assert "DT L=4 (97.5%, 95b)" in ax0_texts
    assert len(ax0_texts) == 4  # 3 key points + 1 DT Raw reference label

    assert "DT Raw: 98.5%" in ax1_texts
    assert "gray L=4 (95.0%, 100b)" in ax1_texts
    assert len(ax1_texts) == 2

    # 3. Dual frontiers on uniform panel: solid horizontal & dashed purple vertical
    lines = captured["ax0_lines"]
    assert isinstance(lines, list)
    assert ("-", "#1B4F72") in lines
    assert ("--", "#6A4C93") in lines

    # 4. Non-frontier points dimmed to alpha=0.45
    alphas = captured["scatter_alphas"]
    assert isinstance(alphas, list)
    assert 0.45 in alphas

    # 5. Legend has both frontiers and DT (Raw) Accuracy Ref., no duplicates
    legend_labels = captured["legend_labels"]
    assert isinstance(legend_labels, list)
    assert "Horizontal Pareto" in legend_labels
    assert "Vertical Pareto" in legend_labels
    assert "DT (Raw) Accuracy Ref." in legend_labels
    assert len(legend_labels) == len(set(legend_labels))


def test_pareto_plot_horizontal_only_falls_back_to_states_without_dl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify horizontal-only legacy CSVs without description_length_mean fall back
    to n_states_mean, keep log X-axis, emit neutral 'st' labels without 'Best',
    and omit Vertical Pareto.
    """
    from matplotlib.figure import Figure

    from src import plot_results as pr

    df = _make_sample_summary_df()
    captured: dict[str, object] = {}
    orig_save = pr._save_figure

    def spy_save(fig: Figure, path: Path) -> None:
        captured["xscale"] = fig.axes[0].get_xscale()
        captured["xlabel"] = fig.axes[-1].get_xlabel()
        captured["annotations"] = [t.get_text() for ax in fig.axes for t in ax.texts]
        legend = fig.legends[0]
        captured["legend_labels"] = [t.get_text() for t in legend.get_texts()]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_save)

    out_path = tmp_path / "pareto_horiz_only.png"
    plot_pareto_complexity_accuracy(df, out_path)
    assert out_path.is_file()
    assert captured["xscale"] == "log"
    assert "States" in str(captured["xlabel"])
    annotations = captured["annotations"]
    assert isinstance(annotations, list)
    assert all("Best" not in txt for txt in annotations)
    assert any("st)" in txt for txt in annotations)
    assert any(txt.startswith("DT Raw: ") for txt in annotations)
    legend_labels = captured["legend_labels"]
    assert isinstance(legend_labels, list)
    assert "Vertical Pareto" not in legend_labels


def test_encoding_comparison_and_feature_order_plot_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Plot 2 separates discretizations and Plot 5 generates a 2-row
    figure (accuracy + description_length_mean in bits) across original,
    mutual_info, and random with matching columns and learners.
    """
    from matplotlib.figure import Figure

    from src import plot_results as pr

    base_df = _make_sample_summary_df()
    base_df["feature_order"] = "original"
    base_df["hyperparams_json"] = "{}"
    base_df["description_length_mean"] = np.where(
        base_df["learner"] == "decision_tree_raw",
        np.nan,
        base_df["n_states_mean"] * 12.0,
    )

    mi_df = base_df[base_df["learner"] != "decision_tree_raw"].copy()
    mi_df["feature_order"] = "mutual_info"
    mi_df["accuracy_reject_as_wrong_mean"] = np.clip(
        mi_df["accuracy_reject_as_wrong_mean"] - 0.02, 0.0, 1.0
    )
    mi_df["description_length_mean"] = mi_df["description_length_mean"] * 0.85

    rand_df = base_df[base_df["learner"] != "decision_tree_raw"].copy()
    rand_df["feature_order"] = "random"
    rand_df["accuracy_reject_as_wrong_mean"] = np.clip(
        rand_df["accuracy_reject_as_wrong_mean"] - 0.04, 0.0, 1.0
    )
    rand_df["description_length_mean"] = rand_df["description_length_mean"] * 1.15

    combined = pd.concat([base_df, mi_df, rand_df], ignore_index=True)

    csv_path = tmp_path / "multi_fo_summary.csv"
    combined.to_csv(csv_path, index=False)

    outputs = generate_all_plots(csv_path, outdir=tmp_path / "out_fo")
    assert "feature_order" in outputs
    assert outputs["feature_order"].is_file()

    # Explicit filter in Plot 2 renders 3 rows (Accuracy, Description Length, States) and omits bar-top text labels
    enc_captured: dict[str, object] = {}
    orig_save = pr._save_figure

    def spy_enc_save(fig: Figure, path: Path) -> None:
        n_cols_enc = len(fig.axes) // 3
        enc_captured["n_axes"] = len(fig.axes)
        enc_captured["row0_ylabel"] = fig.axes[0].get_ylabel()
        enc_captured["row1_ylabel"] = fig.axes[n_cols_enc].get_ylabel()
        enc_captured["row2_ylabel"] = fig.axes[2 * n_cols_enc].get_ylabel()
        enc_captured["bar_texts"] = [t.get_text() for ax in fig.axes for t in ax.texts]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_enc_save)
    out_enc = tmp_path / "enc_filtered.png"
    plot_encoding_comparison(
        combined, out_enc, feature_order="mutual_info", discretization="quantile"
    )
    assert out_enc.is_file()
    assert enc_captured["n_axes"] == 6  # 3 rows x 2 datasets (filtered to quantile)
    assert "Accuracy" in str(enc_captured["row0_ylabel"])
    assert "Mean Description Length" in str(enc_captured["row1_ylabel"])
    assert "bits" in str(enc_captured["row1_ylabel"])
    assert "States" in str(enc_captured["row2_ylabel"])
    assert enc_captured["bar_texts"] == []

    captured: dict[str, object] = {}

    def spy_save(fig: Figure, path: Path) -> None:
        n_cols = len(fig.axes) // 2
        captured["n_axes"] = len(fig.axes)
        captured["top_ylabel"] = fig.axes[0].get_ylabel()
        captured["bottom_ylabel"] = fig.axes[n_cols].get_ylabel()
        captured["top_xticklabels"] = [
            [t.get_text() for t in fig.axes[c].get_xticklabels()] for c in range(n_cols)
        ]
        captured["bottom_xticklabels"] = [
            [t.get_text() for t in fig.axes[n_cols + c].get_xticklabels()]
            for c in range(n_cols)
        ]
        captured["bottom_bar_heights"] = [
            [p.get_height() for p in fig.axes[n_cols].patches]
        ]
        legend = fig.legends[0]
        captured["legend_labels"] = [t.get_text() for t in legend.get_texts()]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_save)

    out_fo = tmp_path / "fo_direct.png"
    plot_feature_order_comparison(combined, out_fo)
    assert out_fo.is_file()

    # 2 rows x 4 (dataset, discretization) panels = 8 axes
    assert captured["n_axes"] == 8
    assert "Accuracy" in str(captured["top_ylabel"])
    assert "Mean Description Length" in str(captured["bottom_ylabel"])
    assert "bits" in str(captured["bottom_ylabel"])
    assert captured["top_xticklabels"] == captured["bottom_xticklabels"]
    assert captured["legend_labels"] == ["Original", "Mutual Info", "Random"]
    bottom_heights = captured["bottom_bar_heights"][0]  # type: ignore[index]
    assert any(np.isfinite(h) and h > 0.0 for h in bottom_heights)


def test_pareto_frontier_and_plot_exclude_non_positive_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-positive n_states_mean (<= 0) are excluded from Pareto frontier & log plot."""
    from matplotlib.figure import Figure

    from src import plot_results as pr

    df = pd.DataFrame(
        {
            "run_id": ["exp_zero"] * 6,
            "dataset": ["banknote"] * 6,
            "n_bins": [2, 4, 8, np.nan, np.nan, np.nan],
            "discretization": ["quantile", "quantile", "quantile", "positional", "positional", "positional"],
            "encoding": ["binary", "symbolic", "symbolic", "vertical_tuple", "vertical_tuple", "vertical_tuple"],
            "base": [np.nan, np.nan, np.nan, 2, 2, 2],
            "precision": [np.nan, np.nan, np.nan, 1, 2, 3],
            "learner": ["rpni_dfa"] * 6,
            "n_states_mean": [0.0, 5.0, 12.0, -3.0, 4.0, 9.0],
            "accuracy_reject_as_wrong_mean": [0.99, 0.88, 0.96, 0.99, 0.90, 0.97],
            "accuracy_reject_as_wrong_std": [0.01] * 6,
            "rejection_rate_mean": [0.0] * 6,
        }
    )

    frontier = compute_pareto_frontier(df)
    states = frontier["n_states_mean"].to_numpy(dtype=float)
    accs = frontier["accuracy_reject_as_wrong_mean"].to_numpy(dtype=float)
    assert np.all(states > 0.0)
    assert np.all(np.diff(states) > 0.0)
    assert np.all(np.diff(accs) > 0.0)
    assert states.tolist() == [4.0, 9.0]

    captured: dict[str, object] = {}
    orig_save = pr._save_figure

    def spy_save(fig: Figure, path: Path) -> None:
        ax = fig.axes[0]
        captured["xlim"] = ax.get_xlim()
        captured["line_x"] = [list(line.get_xdata()) for line in ax.lines]
        captured["scatter_x"] = [
            col.get_offsets()[:, 0].tolist() for col in ax.collections if len(col.get_offsets()) > 0
        ]
        orig_save(fig, path)

    monkeypatch.setattr(pr, "_save_figure", spy_save)

    out_path = tmp_path / "pareto_pos_only.png"
    plot_pareto_complexity_accuracy(df, out_path)
    assert out_path.is_file()

    xlim = captured["xlim"]
    assert isinstance(xlim, tuple)
    assert xlim[0] > 0.0
    for xs in captured["line_x"]:  # type: ignore[union-attr]
        assert all(x > 0.0 for x in xs)
    for xs in captured["scatter_x"]:  # type: ignore[union-attr]
        assert all(x > 0.0 for x in xs)


def test_effective_resolution_non_finite_and_plot4_nan_accuracy_guard(
    tmp_path: Path,
) -> None:
    """Verify compute_effective_resolution rejects inf/overflow and Plot 4 skips NaN accuracy."""
    df_res = pd.DataFrame(
        {
            "encoding": ["binary", "vertical_tuple", "vertical_flat", "vertical_tuple"],
            "n_bins": [np.inf, np.nan, np.nan, np.nan],
            "base": [np.nan, 10, np.inf, 2],
            "precision": [np.nan, 400, 2, 3],
        }
    )
    res = compute_effective_resolution(df_res)
    assert pd.isna(res.iloc[0])
    assert pd.isna(res.iloc[1])  # 10**400 overflows float64 -> NaN
    assert pd.isna(res.iloc[2])
    assert res.iloc[3] == pytest.approx(8.0)

    df_plot = pd.DataFrame(
        [
            {
                "run_id": "exp_nan_p4",
                "dataset": "iris",
                "n_bins": np.nan,
                "discretization": "positional",
                "encoding": "vertical_tuple",
                "base": 2,
                "precision": 2,
                "learner": "rpni_moore",
                "n_states_mean": 4.0,
                "accuracy_reject_as_wrong_mean": 0.88,
                "accuracy_reject_as_wrong_std": 0.02,
                "rejection_rate_mean": 0.05,
            },
            {
                "run_id": "exp_nan_p4",
                "dataset": "iris",
                "n_bins": np.nan,
                "discretization": "positional",
                "encoding": "vertical_tuple",
                "base": 10,
                "precision": 2,
                "learner": "rpni_moore",
                "n_states_mean": 10.0,
                "accuracy_reject_as_wrong_mean": np.nan,
                "accuracy_reject_as_wrong_std": np.nan,
                "rejection_rate_mean": 0.95,
            },
        ]
    )
    out_path = tmp_path / "p4_nan_guard.png"
    plot_vertical_vs_horizontal(df_plot, out_path)
    assert out_path.is_file()
