"""CLI for generating summary plots from experiment CSV files."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

logger = logging.getLogger(__name__)

DPI: Final[int] = 300
DEFAULT_OUTDIR: Final[Path] = Path("results/plots")

REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "dataset",
        "learner",
        "encoding",
        "n_bins",
        "n_states_mean",
        "accuracy_reject_as_wrong_mean",
        "accuracy_reject_as_wrong_std",
        "rejection_rate_mean",
    }
)

AUTOMATA_LEARNERS: Final[frozenset[str]] = frozenset(
    {"rpni_dfa", "rpni_moore", "alergia"}
)
DECISION_TREE_LEARNERS: Final[frozenset[str]] = frozenset(
    {"decision_tree_discretized", "decision_tree_raw"}
)
ENCODING_ORDER: Final[tuple[str, ...]] = ("binary", "gray", "symbolic")
LEARNER_ORDER: Final[tuple[str, ...]] = (
    "rpni_dfa",
    "rpni_moore",
    "alergia",
    "decision_tree_discretized",
    "decision_tree_raw",
)


@dataclass(frozen=True, slots=True)
class LearnerStyle:
    """Visual styling metadata for a learner across all figures."""

    label: str
    color: str
    marker: str
    linestyle: str
    scatter_size: float
    hollow: bool = False
    zorder: int = 3


LEARNER_STYLES: Final[dict[str, LearnerStyle]] = {
    "rpni_dfa": LearnerStyle(
        label="RPNI-DFA",
        color="#0072B2",
        marker="o",
        linestyle="-",
        scatter_size=95.0,
        hollow=True,
        zorder=4,
    ),
    "rpni_moore": LearnerStyle(
        label="RPNI-Moore",
        color="#009E73",
        marker="^",
        linestyle="--",
        scatter_size=55.0,
        hollow=False,
        zorder=5,
    ),
    "alergia": LearnerStyle(
        label="Alergia",
        color="#E69F00",
        marker="s",
        linestyle="-.",
        scatter_size=52.0,
        hollow=False,
        zorder=3,
    ),
    "decision_tree_discretized": LearnerStyle(
        label="DT (Discretized)",
        color="#CC79A7",
        marker="X",
        linestyle=":",
        scatter_size=90.0,
        hollow=False,
        zorder=6,
    ),
    "decision_tree_raw": LearnerStyle(
        label="DT (Raw)",
        color="#D55E00",
        marker="*",
        linestyle="--",
        scatter_size=240.0,
        hollow=False,
        zorder=7,
    ),
}

ENCODING_STYLES: Final[dict[str, tuple[str, str]]] = {
    "binary": ("Binary", "#3B7EA1"),
    "gray": ("Gray Code", "#E08E45"),
    "symbolic": ("Symbolic", "#2A9D8F"),
}

FALLBACK_COLORS: Final[tuple[str, ...]] = (
    "#56B4E9",
    "#F0E442",
    "#8C564B",
    "#7F7F7F",
    "#17BECF",
)

PLOT_RC_PARAMS: Final[dict[str, Any]] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def get_learner_style(learner: str) -> LearnerStyle:
    """Return consistent visual styling for a learner, with safe fallback."""
    if learner in LEARNER_STYLES:
        return LEARNER_STYLES[learner]
    idx = abs(hash(learner)) % len(FALLBACK_COLORS)
    return LearnerStyle(
        label=learner.replace("_", " ").title(),
        color=FALLBACK_COLORS[idx],
        marker="D",
        linestyle="-",
        scatter_size=60.0,
    )


def format_dataset_title(dataset: str) -> str:
    """Format a dataset identifier into a clean subplot title."""
    known = {
        "banknote": "Banknote Authentication",
        "iris": "Iris",
        "wine": "Wine",
        "breast_cancer": "Breast Cancer",
    }
    return known.get(dataset.lower(), dataset.replace("_", " ").title())


def ordered_learners(learners: Sequence[str]) -> list[str]:
    """Return unique learners ordered consistently."""
    present = set(learners)
    ordered = [lrn for lrn in LEARNER_ORDER if lrn in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def derive_output_prefix(df: pd.DataFrame, input_path: Path) -> str:
    """Derive a clean filename prefix identifying the experiment run.

    Uses the CSV's ``run_id`` when a single non-empty value is present;
    otherwise falls back to the input filename stem (without trailing
    ``_summary``).
    """
    if "run_id" in df.columns:
        unique_ids = [
            str(val).strip()
            for val in df["run_id"].dropna().unique()
            if str(val).strip()
        ]
        if len(unique_ids) == 1:
            return re.sub(r"[^A-Za-z0-9._-]+", "_", unique_ids[0])
    stem = input_path.stem
    stem = stem.removesuffix("_summary")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem) or "experiment"


def load_summary_csv(input_path: Path) -> pd.DataFrame:
    """Load and validate an experiment ``_summary.csv`` file."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Summary CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            f"Summary CSV {input_path} is missing required columns: {missing}"
        )
    if df.empty:
        raise ValueError(f"Summary CSV {input_path} contains no rows.")
    return df


def compute_pareto_frontier(
    df: pd.DataFrame,
    complexity_col: str = "n_states_mean",
    accuracy_col: str = "accuracy_reject_as_wrong_mean",
) -> pd.DataFrame:
    """Compute the Pareto-optimal frontier minimizing complexity and maximizing accuracy.

    A point ``(c_i, a_i)`` is non-dominated if no other point ``(c_j, a_j)``
    satisfies ``c_j <= c_i`` and ``a_j >= a_i`` with at least one strict
    inequality. When duplicate ``(c, a)`` pairs exist on the frontier, one
    representative row per unique ``(c, a)`` pair is kept so the frontier line
    stays clean and strictly monotone.

    Returns:
        DataFrame of Pareto-optimal rows sorted by ascending complexity.
    """
    valid = df.dropna(subset=[complexity_col, accuracy_col]).copy()
    if valid.empty:
        return valid

    finite_mask = np.isfinite(valid[complexity_col].to_numpy(dtype=float)) & np.isfinite(
        valid[accuracy_col].to_numpy(dtype=float)
    )
    valid = valid.loc[finite_mask]
    if valid.empty:
        return valid

    sorted_df = valid.sort_values(
        by=[complexity_col, accuracy_col],
        ascending=[True, False],
        kind="mergesort",
    )

    frontier_positions: list[int] = []
    best_acc = -np.inf
    for pos, acc in enumerate(sorted_df[accuracy_col].to_numpy(dtype=float)):
        if acc > best_acc + 1e-12:
            frontier_positions.append(pos)
            best_acc = float(acc)

    return sorted_df.iloc[frontier_positions].copy()


def compute_pooled_std(
    means: np.ndarray,
    stds: np.ndarray,
    counts: np.ndarray | None = None,
) -> float:
    """Combine within-configuration fold stds and between-configuration variance.

    When ``counts`` (per-configuration ``n_folds``) is provided, computes the
    exact pooled sample standard deviation (``ddof=1``) across all underlying
    folds using the law of total variance:
    ``sqrt((sum((n_i - 1) * std_i^2) + sum(n_i * (mean_i - grand_mean)^2)) / (N - 1))``.

    When ``counts`` is ``None``, assumes equally weighted configurations and
    computes ``sqrt(nanmean(stds^2) + var(means, ddof=0))``, reducing exactly
    to ``stds[0]`` for a single configuration.
    """
    means_arr = np.asarray(means, dtype=float)
    stds_arr = np.asarray(stds, dtype=float)
    valid_mask = np.isfinite(means_arr)
    if counts is not None:
        counts_arr = np.asarray(counts, dtype=float)
        valid_mask = valid_mask & np.isfinite(counts_arr) & (counts_arr > 0.0)
        if not np.any(valid_mask):
            return 0.0
        m = means_arr[valid_mask]
        s = stds_arr[valid_mask]
        n = counts_arr[valid_mask]
        total_n = float(np.sum(n))
        if total_n <= 1.0:
            return 0.0
        grand_mean = float(np.sum(n * m) / total_n)
        within_mask = (n > 1.0) & np.isfinite(s)
        within_ss = float(np.sum((n[within_mask] - 1.0) * np.square(s[within_mask])))
        between_ss = float(np.sum(n * np.square(m - grand_mean)))
        return float(np.sqrt(max(0.0, (within_ss + between_ss) / (total_n - 1.0))))

    if not np.any(valid_mask):
        return 0.0
    m = means_arr[valid_mask]
    s = stds_arr[valid_mask]
    finite_stds = s[np.isfinite(s)]
    within_var = float(np.mean(np.square(finite_stds))) if finite_stds.size > 0 else 0.0
    between_var = float(np.var(m, ddof=0))
    return float(np.sqrt(max(0.0, within_var + between_var)))


def _style_grid(ax: Axes, axis: str = "both") -> None:
    """Apply subtle dashed gridlines."""
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.65, alpha=0.35, color="#888888")


def _choose_annotation_offset(
    anchor_x: float,
    anchor_y: float,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    data_xy: np.ndarray,
    placed_boxes: list[tuple[float, float, float, float]],
    box_w_norm: float = 0.34,
    box_h_norm: float = 0.13,
) -> tuple[float, float, str, str]:
    """Select an annotation offset in points that avoids data points and other boxes.

    Evaluates candidate placements around ``(anchor_x, anchor_y)`` in normalized
    axes coordinates and returns ``(dx_pts, dy_pts, ha, va)``.
    """
    x_span = max(x_lim[1] - x_lim[0], 1e-9)
    y_span = max(y_lim[1] - y_lim[0], 1e-9)
    ax_x = (anchor_x - x_lim[0]) / x_span
    ax_y = (anchor_y - y_lim[0]) / y_span

    pts_norm = np.column_stack(
        [
            (data_xy[:, 0] - x_lim[0]) / x_span,
            (data_xy[:, 1] - y_lim[0]) / y_span,
        ]
    )

    # Candidate offsets: (dx_norm, dy_norm, ha, va)
    candidates: tuple[tuple[float, float, str, str], ...] = (
        (0.05, -0.14, "left", "top"),
        (0.05, -0.26, "left", "top"),
        (-0.05, 0.08, "right", "bottom"),
        (0.05, 0.08, "left", "bottom"),
        (-0.05, -0.14, "right", "top"),
        (-0.05, -0.26, "right", "top"),
        (0.05, -0.38, "left", "top"),
        (-0.05, -0.38, "right", "top"),
        (0.14, -0.20, "left", "top"),
        (-0.14, -0.20, "right", "top"),
        (-0.04, 0.16, "right", "bottom"),
        (0.04, 0.16, "left", "bottom"),
    )

    best_score = -np.inf
    best_choice: tuple[float, float, str, str] = (14.0, -28.0, "left", "top")
    best_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    for dx_n, dy_n, ha, va in candidates:
        x0 = ax_x + dx_n if ha == "left" else ax_x + dx_n - box_w_norm
        x1 = x0 + box_w_norm
        y0 = ax_y + dy_n if va == "bottom" else ax_y + dy_n - box_h_norm
        y1 = y0 + box_h_norm

        # Heavily penalize boxes that extend outside the axes bounds.
        out_penalty = 0.0
        if x0 < 0.02:
            out_penalty += (0.02 - x0) * 12.0
        if x1 > 0.98:
            out_penalty += (x1 - 0.98) * 12.0
        if y0 < 0.03:
            out_penalty += (0.03 - y0) * 12.0
        if y1 > 0.93:
            out_penalty += (y1 - 0.93) * 18.0

        # Heavily penalize overlap with previously placed annotation boxes.
        box_penalty = 0.0
        for px0, py0, px1, py1 in placed_boxes:
            ox = max(0.0, min(x1, px1) - max(x0, px0) + 0.02)
            oy = max(0.0, min(y1, py1) - max(y0, py0) + 0.02)
            if ox > 0.0 and oy > 0.0:
                box_penalty += ox * oy * 25.0 + 4.0

        # Penalize data points falling inside or very close to the box.
        margin = 0.025
        dx_dist = np.maximum(
            0.0, np.maximum((x0 - margin) - pts_norm[:, 0], pts_norm[:, 0] - (x1 + margin))
        )
        dy_dist = np.maximum(
            0.0, np.maximum((y0 - margin) - pts_norm[:, 1], pts_norm[:, 1] - (y1 + margin))
        )
        dists = np.hypot(dx_dist, dy_dist)
        inside_count = int(np.sum(dists == 0.0))
        min_dist = float(np.min(dists)) if len(dists) > 0 else 1.0

        # Prefer short leader lines when equally clear.
        arrow_len = float(np.hypot(dx_n, dy_n))
        score = min_dist * 3.0 - inside_count * 2.5 - out_penalty - box_penalty - arrow_len * 0.6
        if score > best_score:
            best_score = score
            # Approximate conversion from normalized axes fraction to display points.
            best_choice = (dx_n * 330.0, dy_n * 250.0, ha, va)
            best_box = (x0, y0, x1, y1)

    placed_boxes.append(best_box)
    return best_choice


def plot_pareto_complexity_accuracy(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate Plot 1: Pareto complexity vs. accuracy scatter plot per dataset."""
    datasets = list(dict.fromkeys(df["dataset"].astype(str)))
    n_datasets = len(datasets)
    all_learners = ordered_learners(df["learner"].astype(str).tolist())

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_raw = plt.subplots(
            1,
            n_datasets,
            figsize=(6.4 * n_datasets, 5.2),
            squeeze=False,
        )
        axes: list[Axes] = list(axes_raw[0])

        for ax, dataset in zip(axes, datasets, strict=True):
            sub = df[df["dataset"] == dataset].copy()
            _style_grid(ax, axis="both")

            # Draw automata Pareto frontier first so markers sit cleanly on top.
            automata_sub = sub[sub["learner"].isin(AUTOMATA_LEARNERS)]
            pareto_automata = compute_pareto_frontier(automata_sub)
            if len(pareto_automata) >= 2:
                ax.plot(
                    pareto_automata["n_states_mean"],
                    pareto_automata["accuracy_reject_as_wrong_mean"],
                    color="#1B4F72",
                    linestyle="-",
                    linewidth=1.7,
                    alpha=0.75,
                    zorder=2,
                )

            # Horizontal accuracy reference line for raw Decision Tree baseline.
            dt_raw = sub[sub["learner"] == "decision_tree_raw"]
            best_dt_raw: pd.Series | None = None
            if not dt_raw.empty:
                dt_raw_pareto = compute_pareto_frontier(dt_raw)
                if not dt_raw_pareto.empty:
                    best_dt_raw = dt_raw_pareto.iloc[-1]
                    raw_acc = float(best_dt_raw["accuracy_reject_as_wrong_mean"])
                    raw_style = get_learner_style("decision_tree_raw")
                    ax.axhline(
                        raw_acc,
                        color=raw_style.color,
                        linestyle=":",
                        linewidth=1.2,
                        alpha=0.55,
                        zorder=1,
                    )

            # Plot each learner present in this dataset.
            for learner in ordered_learners(sub["learner"].astype(str).tolist()):
                lsub = sub[sub["learner"] == learner]
                style = get_learner_style(learner)
                if style.hollow:
                    ax.scatter(
                        lsub["n_states_mean"],
                        lsub["accuracy_reject_as_wrong_mean"],
                        s=style.scatter_size,
                        marker=style.marker,
                        facecolors="none",
                        edgecolors=style.color,
                        linewidths=1.8,
                        zorder=style.zorder,
                    )
                else:
                    edge_color = (
                        "#222222" if learner in DECISION_TREE_LEARNERS else "white"
                    )
                    edge_width = (
                        0.8 if learner in DECISION_TREE_LEARNERS else 0.6
                    )
                    ax.scatter(
                        lsub["n_states_mean"],
                        lsub["accuracy_reject_as_wrong_mean"],
                        s=style.scatter_size,
                        marker=style.marker,
                        color=style.color,
                        edgecolors=edge_color,
                        linewidths=edge_width,
                        alpha=0.92,
                        zorder=style.zorder,
                    )

            # Comfortable axis limits computed before placing annotations.
            x_min = float(sub["n_states_mean"].min())
            x_max = float(sub["n_states_mean"].max())
            x_pad = max(1.5, (x_max - x_min) * 0.09)
            x_lim = (max(0.0, x_min - x_pad), x_max + x_pad)
            ax.set_xlim(*x_lim)

            y_min = float(sub["accuracy_reject_as_wrong_mean"].min())
            y_max = float(sub["accuracy_reject_as_wrong_mean"].max())
            y_pad = max(0.015, (y_max - y_min) * 0.14)
            y_lim = (max(0.0, y_min - y_pad), min(1.015, y_max + y_pad))
            ax.set_ylim(*y_lim)

            data_xy = (
                sub[["n_states_mean", "accuracy_reject_as_wrong_mean"]]
                .dropna()
                .to_numpy(dtype=float)
            )
            placed_boxes: list[tuple[float, float, float, float]] = []
            enc_short_map = {"binary": "bin", "gray": "gray", "symbolic": "sym"}

            # Annotate the highest-accuracy automata Pareto point and DT (Raw).
            if not pareto_automata.empty:
                best_auto = pareto_automata.iloc[-1]
                best_x = float(best_auto["n_states_mean"])
                best_y = float(best_auto["accuracy_reject_as_wrong_mean"])
                raw_enc = str(best_auto["encoding"])
                enc_tag = enc_short_map.get(raw_enc, raw_enc[:4])
                bins_val = best_auto["n_bins"]
                bins_tag = f", b={int(bins_val)}" if pd.notna(bins_val) else ""
                dx, dy, ha, va = _choose_annotation_offset(
                    best_x, best_y, x_lim, y_lim, data_xy, placed_boxes
                )
                ax.annotate(
                    f"Best Automaton\n({best_x:.1f} st, {best_y:.1%}, {enc_tag}{bins_tag})",
                    xy=(best_x, best_y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=8.2,
                    color="#1B4F72",
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.28",
                        "facecolor": "white",
                        "edgecolor": "#1B4F72",
                        "alpha": 0.92,
                        "linewidth": 0.8,
                    },
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#4A5568",
                        "linestyle": "--",
                        "connectionstyle": "arc3,rad=0.18",
                        "lw": 1.0,
                        "shrinkA": 2,
                        "shrinkB": 7,
                    },
                    zorder=8,
                )

            if best_dt_raw is not None:
                raw_x = float(best_dt_raw["n_states_mean"])
                raw_y = float(best_dt_raw["accuracy_reject_as_wrong_mean"])
                dx, dy, ha, va = _choose_annotation_offset(
                    raw_x,
                    raw_y,
                    x_lim,
                    y_lim,
                    data_xy,
                    placed_boxes,
                    box_w_norm=0.28,
                )
                ax.annotate(
                    f"DT (Raw)\n({raw_x:.1f} nodes, {raw_y:.1%})",
                    xy=(raw_x, raw_y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=8.2,
                    color="#A63603",
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.28",
                        "facecolor": "white",
                        "edgecolor": "#D55E00",
                        "alpha": 0.92,
                        "linewidth": 0.8,
                    },
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#D55E00",
                        "lw": 1.0,
                        "shrinkA": 0,
                        "shrinkB": 6,
                    },
                    zorder=8,
                )

            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.set_title(format_dataset_title(dataset), pad=10)
            ax.set_xlabel("Model Complexity (States / Tree Nodes)")
            if ax is axes[0]:
                ax.set_ylabel("Test Accuracy (Reject = Wrong)")

        # Build a clean shared legend distinguishing Automata vs. DecisionTree.
        handles: list[Line2D] = []
        for learner in all_learners:
            style = get_learner_style(learner)
            mfc = "none" if style.hollow else style.color
            mec = (
                style.color
                if style.hollow
                else ("#222222" if learner in DECISION_TREE_LEARNERS else "white")
            )
            ms = 9.5 if learner == "decision_tree_raw" else 7.2
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=style.marker,
                    color="none",
                    markerfacecolor=mfc,
                    markeredgecolor=mec,
                    markeredgewidth=1.5 if style.hollow else 0.8,
                    markersize=ms,
                    label=style.label,
                )
            )
        handles.append(
            Line2D(
                [0],
                [0],
                color="#1B4F72",
                linestyle="-",
                linewidth=1.7,
                label="Automata Pareto Frontier",
            )
        )
        if "decision_tree_raw" in all_learners:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=get_learner_style("decision_tree_raw").color,
                    linestyle=":",
                    linewidth=1.3,
                    label="DT (Raw) Accuracy Ref.",
                )
            )

        fig.suptitle(
            "Complexity vs. Accuracy Pareto Trade-off: Automata vs. Decision Trees",
            y=0.98,
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(len(handles), 4),
            columnspacing=1.3,
            handletextpad=0.5,
        )
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.93))
        _save_figure(fig, output_path)
    return output_path


def plot_encoding_comparison(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate Plot 2: Grouped bar charts comparing binary, gray, and symbolic."""
    enc_df = df[df["encoding"].isin(ENCODING_ORDER)].copy()
    if enc_df.empty:
        raise ValueError(
            "No rows with encoding in ('binary', 'gray', 'symbolic') found."
        )

    datasets = list(dict.fromkeys(enc_df["dataset"].astype(str)))
    n_datasets = len(datasets)
    encodings = [enc for enc in ENCODING_ORDER if enc in set(enc_df["encoding"])]
    n_enc = len(encodings)

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            2,
            n_datasets,
            figsize=(5.8 * n_datasets, 7.6),
            squeeze=False,
        )

        bar_width = 0.72 / max(n_enc, 1)

        for col_idx, dataset in enumerate(datasets):
            sub = enc_df[enc_df["dataset"] == dataset]
            learners = ordered_learners(sub["learner"].astype(str).tolist())
            x_positions = np.arange(len(learners), dtype=float)

            grouped = (
                sub.groupby(["learner", "encoding"], as_index=False)
                .agg(
                    acc_mean=("accuracy_reject_as_wrong_mean", "mean"),
                    states_mean=("n_states_mean", "mean"),
                )
            )

            ax_acc: Axes = axes_grid[0, col_idx]
            ax_states: Axes = axes_grid[1, col_idx]
            _style_grid(ax_acc, axis="y")
            _style_grid(ax_states, axis="y")

            acc_vals_all: list[float] = []
            state_vals_all: list[float] = []

            for enc_idx, enc in enumerate(encodings):
                label, color = ENCODING_STYLES.get(
                    enc, (enc.title(), FALLBACK_COLORS[enc_idx % len(FALLBACK_COLORS)])
                )
                offset = (enc_idx - (n_enc - 1) / 2.0) * bar_width

                acc_heights: list[float] = []
                state_heights: list[float] = []
                for learner in learners:
                    match = grouped[
                        (grouped["learner"] == learner)
                        & (grouped["encoding"] == enc)
                    ]
                    acc_val = float(match["acc_mean"].iloc[0]) if not match.empty else np.nan
                    st_val = float(match["states_mean"].iloc[0]) if not match.empty else np.nan
                    acc_heights.append(acc_val)
                    state_heights.append(st_val)

                acc_vals_all.extend(v for v in acc_heights if np.isfinite(v))
                state_vals_all.extend(v for v in state_heights if np.isfinite(v))

                bars_acc = ax_acc.bar(
                    x_positions + offset,
                    acc_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    label=label if col_idx == 0 else None,
                    zorder=3,
                )
                bars_st = ax_states.bar(
                    x_positions + offset,
                    state_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )

                for bar in bars_acc:
                    height = bar.get_height()
                    if np.isfinite(height):
                        ax_acc.annotate(
                            f"{height:.1%}",
                            xy=(bar.get_x() + bar.get_width() / 2.0, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=8.0,
                            color="#222222",
                        )

                for bar in bars_st:
                    height = bar.get_height()
                    if np.isfinite(height):
                        ax_states.annotate(
                            f"{height:.1f}",
                            xy=(bar.get_x() + bar.get_width() / 2.0, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=8.0,
                            color="#222222",
                        )

            learner_labels = [get_learner_style(lrn).label for lrn in learners]
            for ax in (ax_acc, ax_states):
                ax.set_xticks(x_positions)
                ax.set_xticklabels(learner_labels)

            if acc_vals_all:
                acc_min = min(acc_vals_all)
                acc_max = max(acc_vals_all)
                lower = max(0.0, np.floor((acc_min - 0.06) * 20.0) / 20.0)
                upper = min(1.04, acc_max + max(0.035, (acc_max - lower) * 0.18))
                ax_acc.set_ylim(lower, upper)
            ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax_acc.set_title(format_dataset_title(dataset))

            if state_vals_all:
                ax_states.set_ylim(0.0, max(state_vals_all) * 1.18)

            ax_states.set_xlabel("Learner")
            if col_idx == 0:
                ax_acc.set_ylabel("Mean Test Accuracy\n(Reject = Wrong)")
                ax_states.set_ylabel("Mean Automaton Size\n(Number of States)")

        handles, labels = axes_grid[0, 0].get_legend_handles_labels()
        fig.suptitle(
            "Encoding Comparison Across Learners (Mean over n_bins & Discretization)",
            y=0.98,
        )
        fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(handles),
            title=None,
            columnspacing=1.8,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        _save_figure(fig, output_path)
    return output_path


def plot_n_bins_effect(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate Plot 3: Effect of ``n_bins`` on accuracy (±std) and rejection rate."""
    binned_df = df[df["n_bins"].notna()].copy()
    if binned_df.empty:
        raise ValueError("Summary CSV contains no rows with non-null n_bins.")

    binned_df["n_bins_int"] = binned_df["n_bins"].astype(int)
    datasets = list(dict.fromkeys(binned_df["dataset"].astype(str)))
    n_datasets = len(datasets)
    all_binned_learners = ordered_learners(binned_df["learner"].astype(str).tolist())
    has_raw_dt = bool((df["learner"] == "decision_tree_raw").any())

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            2,
            n_datasets,
            figsize=(6.2 * n_datasets, 7.6),
            squeeze=False,
        )

        for col_idx, dataset in enumerate(datasets):
            sub = binned_df[binned_df["dataset"] == dataset]
            bins_sorted = sorted(sub["n_bins_int"].unique().tolist())
            x_idx = np.arange(len(bins_sorted), dtype=float)
            bin_to_x = {b: float(i) for i, b in enumerate(bins_sorted)}

            ax_acc: Axes = axes_grid[0, col_idx]
            ax_rej: Axes = axes_grid[1, col_idx]
            _style_grid(ax_acc, axis="both")
            _style_grid(ax_rej, axis="both")

            # Raw Decision Tree reference line on accuracy axis.
            dt_raw = df[
                (df["dataset"] == dataset)
                & (df["learner"] == "decision_tree_raw")
            ]
            acc_lows: list[float] = []
            acc_highs: list[float] = []
            if not dt_raw.empty:
                raw_acc = float(dt_raw["accuracy_reject_as_wrong_mean"].mean())
                raw_style = get_learner_style("decision_tree_raw")
                if np.isfinite(raw_acc):
                    ax_acc.axhline(
                        raw_acc,
                        color=raw_style.color,
                        linestyle="--",
                        linewidth=1.4,
                        alpha=0.8,
                        zorder=2,
                    )
                    acc_lows.append(raw_acc)
                    acc_highs.append(raw_acc)

            rej_max = 0.0
            ds_learners = ordered_learners(sub["learner"].astype(str).tolist())
            for learner in ds_learners:
                lsub = sub[sub["learner"] == learner]
                style = get_learner_style(learner)

                xs: list[float] = []
                acc_means: list[float] = []
                acc_stds: list[float] = []
                rej_means: list[float] = []

                for b in bins_sorted:
                    bsub = lsub[lsub["n_bins_int"] == b]
                    if bsub.empty:
                        continue
                    m_arr = bsub["accuracy_reject_as_wrong_mean"].to_numpy(dtype=float)
                    s_arr = bsub["accuracy_reject_as_wrong_std"].to_numpy(dtype=float)
                    counts_arr = (
                        bsub["n_folds"].to_numpy(dtype=float)
                        if "n_folds" in bsub.columns
                        else None
                    )
                    valid_acc = np.isfinite(m_arr)
                    if not np.any(valid_acc):
                        continue
                    xs.append(bin_to_x[b])
                    if counts_arr is not None:
                        w_mask = valid_acc & np.isfinite(counts_arr) & (counts_arr > 0.0)
                        mean_val = (
                            float(np.average(m_arr[w_mask], weights=counts_arr[w_mask]))
                            if np.any(w_mask)
                            else float(np.mean(m_arr[valid_acc]))
                        )
                    else:
                        mean_val = float(np.mean(m_arr[valid_acc]))
                    acc_means.append(mean_val)
                    acc_stds.append(compute_pooled_std(m_arr, s_arr, counts=counts_arr))
                    rej_means.append(float(bsub["rejection_rate_mean"].mean()))

                if not xs:
                    continue

                x_arr = np.asarray(xs, dtype=float)
                mean_arr = np.asarray(acc_means, dtype=float)
                std_arr = np.asarray(acc_stds, dtype=float)
                low_arr = np.clip(mean_arr - std_arr, 0.0, 1.0)
                high_arr = np.clip(mean_arr + std_arr, 0.0, 1.0)
                rej_arr = np.asarray(rej_means, dtype=float)

                acc_lows.append(float(np.min(low_arr)))
                acc_highs.append(float(np.max(high_arr)))
                rej_max = max(rej_max, float(np.max(rej_arr)))

                mfc = "white" if style.hollow else style.color
                ms = 7.2 if style.hollow else 6.0
                mew = 1.8 if style.hollow else 0.9

                # Accuracy line + ±1 std band.
                ax_acc.fill_between(
                    x_arr,
                    low_arr,
                    high_arr,
                    color=style.color,
                    alpha=0.13,
                    linewidth=0.0,
                    zorder=max(1, style.zorder - 2),
                )
                ax_acc.plot(
                    x_arr,
                    mean_arr,
                    color=style.color,
                    linestyle=style.linestyle,
                    linewidth=2.0,
                    marker=style.marker,
                    markersize=ms,
                    markerfacecolor=mfc,
                    markeredgecolor=style.color,
                    markeredgewidth=mew,
                    zorder=style.zorder,
                )

                # Rejection rate line.
                ax_rej.plot(
                    x_arr,
                    rej_arr,
                    color=style.color,
                    linestyle=style.linestyle,
                    linewidth=2.0,
                    marker=style.marker,
                    markersize=ms,
                    markerfacecolor=mfc,
                    markeredgecolor=style.color,
                    markeredgewidth=mew,
                    zorder=style.zorder,
                )

            for ax in (ax_acc, ax_rej):
                ax.set_xticks(x_idx)
                ax.set_xticklabels([str(b) for b in bins_sorted])
                ax.set_xlim(-0.18, len(bins_sorted) - 1 + 0.18)

            if acc_lows and acc_highs:
                y_lo = max(0.0, min(acc_lows) - 0.03)
                y_hi = min(1.02, max(acc_highs) + 0.025)
                ax_acc.set_ylim(y_lo, y_hi)
            ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax_acc.set_title(format_dataset_title(dataset))

            rej_upper = max(0.004, rej_max * 1.35) if rej_max > 0.0 else 0.01
            ax_rej.set_ylim(-rej_upper * 0.07, rej_upper)
            rej_decimals = 2 if rej_upper < 0.02 else 1
            ax_rej.yaxis.set_major_formatter(
                PercentFormatter(xmax=1.0, decimals=rej_decimals)
            )
            ax_rej.set_xlabel("Number of Discretization Bins (n_bins)")

            if col_idx == 0:
                ax_acc.set_ylabel("Test Accuracy ± 1 SD\n(Reject = Wrong)")
                ax_rej.set_ylabel("Mean Rejection Rate")

        # Shared legend for learners.
        handles: list[Line2D] = []
        for learner in all_binned_learners:
            style = get_learner_style(learner)
            mfc = "white" if style.hollow else style.color
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style.color,
                    linestyle=style.linestyle,
                    linewidth=2.0,
                    marker=style.marker,
                    markersize=7.0 if style.hollow else 6.0,
                    markerfacecolor=mfc,
                    markeredgecolor=style.color,
                    markeredgewidth=1.7 if style.hollow else 0.9,
                    label=style.label,
                )
            )
        if has_raw_dt:
            raw_style = get_learner_style("decision_tree_raw")
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=raw_style.color,
                    linestyle="--",
                    linewidth=1.5,
                    label="DT (Raw) Baseline",
                )
            )

        fig.suptitle(
            "Effect of Discretization Granularity (n_bins) on Accuracy & Rejection Rate\n"
            "(Mean ± Pooled 1 SD over Encodings & Discretization)",
            y=0.985,
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=min(len(handles), 5),
            columnspacing=1.4,
            handlelength=2.3,
        )
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.91))
        _save_figure(fig, output_path)
    return output_path


def _save_figure(fig: Figure, output_path: Path) -> None:
    """Save a matplotlib figure at 300 DPI and release memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", output_path)


def generate_all_plots(
    input_path: Path,
    outdir: Path = DEFAULT_OUTDIR,
) -> dict[str, Path]:
    """Load summary CSV and generate all three diagnostic PNG plots."""
    df = load_summary_csv(input_path)
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = derive_output_prefix(df, input_path)

    outputs: dict[str, Path] = {
        "pareto": plot_pareto_complexity_accuracy(
            df, outdir / f"{prefix}_pareto_complexity_accuracy.png"
        ),
        "encoding": plot_encoding_comparison(
            df, outdir / f"{prefix}_encoding_comparison.png"
        ),
        "n_bins": plot_n_bins_effect(
            df, outdir / f"{prefix}_n_bins_effect.png"
        ),
    }
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate 300-DPI PNG summary plots from an experiment "
            "*_summary.csv file."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the experiment *_summary.csv file.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory for generated PNG plots (default: {DEFAULT_OUTDIR}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress informational log messages.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating experiment plots."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    generate_all_plots(input_path=args.input, outdir=args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
