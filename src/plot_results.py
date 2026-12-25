"""CLI for generating summary plots from experiment CSV files."""

from __future__ import annotations

import argparse
import json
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
from matplotlib.ticker import FuncFormatter, PercentFormatter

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
VERTICAL_ENCODINGS: Final[frozenset[str]] = frozenset(
    {"vertical_tuple", "vertical_flat"}
)
DISCRETIZATION_ORDER: Final[tuple[str, ...]] = (
    "uniform",
    "quantile",
    "kmeans",
    "positional",
)
FEATURE_ORDER_DISPLAY: Final[tuple[str, ...]] = (
    "original",
    "mutual_info",
    "random",
)
VERTICAL_VS_HORIZONTAL_ORDER: Final[tuple[str, ...]] = (
    "symbolic",
    "binary",
    "vertical_tuple_b2",
    "vertical_flat_b2",
    "vertical_tuple_b10",
    "vertical_flat_b10",
)
VERTICAL_VS_HORIZONTAL_LEARNERS: Final[tuple[str, ...]] = (
    "rpni_moore",
    "alergia",
)
RESOLUTION_TICKS: Final[tuple[int, ...]] = (2, 4, 8, 10, 16, 100, 1000)
REJECTION_ANNOTATION_THRESHOLD: Final[float] = 0.10
LEARNER_ORDER: Final[tuple[str, ...]] = (
    "rpni_dfa",
    "rpni_moore",
    "alergia",
    "decision_tree_discretized",
    "decision_tree_raw",
)

ALERGIA_EPS_COLORS: Final[tuple[str, ...]] = (
    "#E69F00",
    "#B85D00",
    "#F0B429",
    "#8C564B",
    "#D97706",
)
ALERGIA_EPS_MARKERS: Final[tuple[str, ...]] = ("s", "D", "P", "v", "p")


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

FEATURE_ORDER_STYLES: Final[dict[str, tuple[str, str]]] = {
    "original": ("Original", "#3B7EA1"),
    "mutual_info": ("Mutual Info", "#2A9D8F"),
    "random": ("Random", "#E08E45"),
}


@dataclass(frozen=True, slots=True)
class ResolutionCurveStyle:
    """Visual styling metadata for a curve in Plot 4 (effective resolution)."""

    label: str
    color: str
    marker: str
    linestyle: str
    zorder: int = 3


VERTICAL_VS_HORIZONTAL_STYLES: Final[dict[str, ResolutionCurveStyle]] = {
    "symbolic": ResolutionCurveStyle(
        label="Horiz: Symbolic",
        color="#2A9D8F",
        marker="o",
        linestyle="-",
        zorder=5,
    ),
    "binary": ResolutionCurveStyle(
        label="Horiz: Binary",
        color="#0072B2",
        marker="s",
        linestyle="--",
        zorder=4,
    ),
    "vertical_tuple_b2": ResolutionCurveStyle(
        label="Vert: Tuple (b=2)",
        color="#6A4C93",
        marker="^",
        linestyle="-",
        zorder=6,
    ),
    "vertical_flat_b2": ResolutionCurveStyle(
        label="Vert: Flat (b=2)",
        color="#E69F00",
        marker="D",
        linestyle="-.",
        zorder=5,
    ),
    "vertical_tuple_b10": ResolutionCurveStyle(
        label="Vert: Tuple (b=10)",
        color="#C83E4D",
        marker="v",
        linestyle="-",
        zorder=6,
    ),
    "vertical_flat_b10": ResolutionCurveStyle(
        label="Vert: Flat (b=10)",
        color="#CC79A7",
        marker="P",
        linestyle=":",
        zorder=5,
    ),
    "vertical_tuple": ResolutionCurveStyle(
        label="Vert: Tuple",
        color="#6A4C93",
        marker="^",
        linestyle="-",
        zorder=6,
    ),
    "vertical_flat": ResolutionCurveStyle(
        label="Vert: Flat",
        color="#E69F00",
        marker="D",
        linestyle="-.",
        zorder=5,
    ),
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
    "axes.titlesize": 11.5,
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
    "figure.titlesize": 13.0,
    "figure.titleweight": "bold",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def _parse_alergia_eps_from_json(raw_json: object) -> str | None:
    """Extract canonical string representation of ``eps`` from ``hyperparams_json``."""
    if pd.isna(raw_json):
        return None
    try:
        parsed = json.loads(str(raw_json))
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict) or "eps" not in parsed:
        return None
    eps_val = parsed["eps"]
    if eps_val == "auto":
        return "auto"
    try:
        return f"{float(eps_val):g}"
    except (TypeError, ValueError):
        return str(eps_val)


def extract_alergia_eps(df: pd.DataFrame) -> pd.Series:
    """Return a Series with canonical ``eps`` string for Alergia rows and ``None`` elsewhere."""
    result = pd.Series([None] * len(df), index=df.index, dtype=object)
    alergia_mask = df["learner"].astype(str) == "alergia"
    if not alergia_mask.any():
        return result

    if "alergia_eps" in df.columns:
        for idx in df.index[alergia_mask]:
            val = df.at[idx, "alergia_eps"]
            if pd.notna(val):
                sval = str(val).strip().lower()
                if sval == "auto":
                    result.at[idx] = "auto"
                else:
                    try:
                        result.at[idx] = f"{float(sval):g}"
                    except ValueError:
                        result.at[idx] = sval
    elif "hyperparams_json" in df.columns:
        for idx in df.index[alergia_mask]:
            result.at[idx] = _parse_alergia_eps_from_json(
                df.at[idx, "hyperparams_json"]
            )
    return result


def _eps_sort_key(eps_str: str) -> tuple[int, float, str]:
    """Deterministic sort key placing numeric eps in ascending order before 'auto'."""
    if eps_str == "auto":
        return (1, float("inf"), eps_str)
    try:
        return (0, float(eps_str), eps_str)
    except ValueError:
        return (2, float("inf"), eps_str)


def _normalize_eps_filter(eps_value: str | float) -> str:
    """Normalize a user-provided ``alergia_eps`` filter value."""
    if isinstance(eps_value, str):
        cleaned = eps_value.strip().lower()
        if cleaned == "auto":
            return "auto"
        return f"{float(cleaned):g}"
    return f"{float(eps_value):g}"


def _prepare_stratified_df(
    df: pd.DataFrame,
    *,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
    filter_feature_order_to_single: bool = True,
) -> tuple[pd.DataFrame, str | None, list[str]]:
    """Filter explicit dimensions and annotate ``learner_key`` for distinct Alergia eps.

    Guarantees no silent averaging over ``feature_order`` or ``alergia_eps``:
        - When ``filter_feature_order_to_single=True`` and ``feature_order`` column
          is present, filters explicitly to ``feature_order`` (defaulting to
          ``"original"`` if present, else the first sorted value).
        - When ``discretization`` is specified, keeps matching discretization rows
          plus ``decision_tree_raw`` reference rows.
        - When ``alergia_eps`` is specified, filters Alergia rows to that ``eps``;
          otherwise, if multiple Alergia ``eps`` values exist, assigns distinct
          ``learner_key`` entries (``alergia__eps=<val>``) so each ``eps`` is
          plotted as its own curve/bar/row.

    Returns:
        ``(prepared_df, selected_feature_order, distinct_alergia_eps)``.
    """
    work = df.copy()
    work["_alergia_eps"] = extract_alergia_eps(work)

    # 1. Explicit feature_order handling
    selected_fo: str | None = None
    if "feature_order" in work.columns:
        present_fos = [
            str(v)
            for v in work["feature_order"].dropna().unique().tolist()
            if str(v).strip()
        ]
        if feature_order is not None:
            target_fo = feature_order.strip().lower()
            raw_mask = work["learner"].astype(str) == "decision_tree_raw"
            fo_mask = work["feature_order"].astype(str) == target_fo
            if not fo_mask.any():
                raise ValueError(
                    f"No rows found for feature_order={target_fo!r}. "
                    f"Available: {sorted(present_fos)}"
                )
            work = work[fo_mask | raw_mask].copy()
            selected_fo = target_fo
        elif filter_feature_order_to_single and present_fos:
            selected_fo = (
                "original" if "original" in present_fos else min(present_fos)
            )
            if len(present_fos) > 1:
                raw_mask = work["learner"].astype(str) == "decision_tree_raw"
                fo_mask = work["feature_order"].astype(str) == selected_fo
                work = work[fo_mask | raw_mask].copy()

    # 2. Explicit discretization filter (when requested)
    if discretization is not None:
        if "discretization" not in work.columns:
            raise ValueError(
                "Cannot filter by discretization: column 'discretization' is absent."
            )
        target_disc = discretization.strip().lower()
        raw_mask = work["learner"].astype(str) == "decision_tree_raw"
        disc_mask = work["discretization"].astype(str) == target_disc
        if not disc_mask.any():
            available_discs = sorted(
                {
                    str(v)
                    for v in work["discretization"].dropna().unique().tolist()
                    if str(v) != "none"
                }
            )
            raise ValueError(
                f"No rows found for discretization={target_disc!r}. "
                f"Available: {available_discs}"
            )
        work = work[disc_mask | raw_mask].copy()

    # 3. Explicit alergia_eps filter or separation
    if alergia_eps is not None:
        target_eps = _normalize_eps_filter(alergia_eps)
        is_alergia = work["learner"].astype(str) == "alergia"
        matches_eps = work["_alergia_eps"] == target_eps
        if is_alergia.any() and not (is_alergia & matches_eps).any():
            avail_eps = sorted(
                {str(v) for v in work.loc[is_alergia, "_alergia_eps"].dropna()},
                key=_eps_sort_key,
            )
            raise ValueError(
                f"No Alergia rows found for alergia_eps={target_eps!r}. "
                f"Available: {avail_eps}"
            )
        work = work[~is_alergia | matches_eps].copy()

    alergia_eps_vals = sorted(
        {
            str(v)
            for v in work.loc[
                work["learner"].astype(str) == "alergia", "_alergia_eps"
            ].dropna()
        },
        key=_eps_sort_key,
    )

    if len(alergia_eps_vals) > 1:
        work["learner_key"] = [
            f"alergia__eps={eps}"
            if str(lrn) == "alergia" and eps is not None
            else str(lrn)
            for lrn, eps in zip(
                work["learner"].astype(str), work["_alergia_eps"], strict=True
            )
        ]
    else:
        work["learner_key"] = work["learner"].astype(str)

    return work, selected_fo, alergia_eps_vals


def get_learner_style(learner_key: str) -> LearnerStyle:
    """Return consistent visual styling for a learner or ``alergia__eps=...`` key."""
    if learner_key in LEARNER_STYLES:
        return LEARNER_STYLES[learner_key]
    if learner_key.startswith("alergia__eps="):
        eps_str = learner_key.split("alergia__eps=", 1)[1]
        idx = abs(hash(eps_str)) % len(ALERGIA_EPS_COLORS)
        return LearnerStyle(
            label=f"Alergia (eps={eps_str})",
            color=ALERGIA_EPS_COLORS[idx],
            marker=ALERGIA_EPS_MARKERS[idx % len(ALERGIA_EPS_MARKERS)],
            linestyle="-.",
            scatter_size=52.0,
            hollow=False,
            zorder=3,
        )
    idx = abs(hash(learner_key)) % len(FALLBACK_COLORS)
    return LearnerStyle(
        label=learner_key.replace("_", " ").title(),
        color=FALLBACK_COLORS[idx],
        marker="D",
        linestyle="-",
        scatter_size=60.0,
    )


def _alergia_style_map(learner_keys: Sequence[str]) -> dict[str, LearnerStyle]:
    """Assign deterministic, distinct colors/markers when multiple Alergia eps exist."""
    eps_keys = sorted(
        {k for k in learner_keys if k.startswith("alergia__eps=")},
        key=lambda k: _eps_sort_key(k.split("alergia__eps=", 1)[1]),
    )
    overrides: dict[str, LearnerStyle] = {}
    for idx, key in enumerate(eps_keys):
        eps_str = key.split("alergia__eps=", 1)[1]
        overrides[key] = LearnerStyle(
            label=f"Alergia (eps={eps_str})",
            color=ALERGIA_EPS_COLORS[idx % len(ALERGIA_EPS_COLORS)],
            marker=ALERGIA_EPS_MARKERS[idx % len(ALERGIA_EPS_MARKERS)],
            linestyle="-.",
            scatter_size=52.0,
            hollow=False,
            zorder=3,
        )
    return overrides


def _resolve_style(
    learner_key: str,
    overrides: dict[str, LearnerStyle],
) -> LearnerStyle:
    return overrides.get(learner_key, get_learner_style(learner_key))


def _is_automaton_key(learner_key: str) -> bool:
    return learner_key in AUTOMATA_LEARNERS or learner_key.startswith("alergia__eps=")


def format_dataset_title(dataset: str) -> str:
    """Format a dataset identifier into a clean subplot title."""
    known = {
        "banknote": "Banknote Authentication",
        "iris": "Iris",
        "wine": "Wine",
        "breast_cancer": "Breast Cancer",
    }
    return known.get(dataset.lower(), dataset.replace("_", " ").title())


def format_discretization_label(discretization: str) -> str:
    """Format a discretization strategy for panel titles."""
    mapping = {
        "uniform": "Uniform",
        "quantile": "Quantile",
        "kmeans": "K-Means",
        "positional": "Positional",
    }
    return mapping.get(discretization.lower(), discretization.title())


def ordered_learners(learners: Sequence[str]) -> list[str]:
    """Return unique learners (including ``alergia__eps=...``) in canonical order."""
    present = set(learners)
    ordered: list[str] = []
    for base_lrn in LEARNER_ORDER:
        if base_lrn == "alergia":
            if "alergia" in present:
                ordered.append("alergia")
            eps_variants = sorted(
                (k for k in present if k.startswith("alergia__eps=")),
                key=lambda k: _eps_sort_key(k.split("alergia__eps=", 1)[1]),
            )
            ordered.extend(eps_variants)
        elif base_lrn in present:
            ordered.append(base_lrn)
    extras = sorted(present - set(ordered))
    return ordered + extras


def ordered_discretizations(discretizations: Sequence[str]) -> list[str]:
    """Return unique discretization strategies ordered consistently."""
    present = {
        str(d) for d in discretizations if pd.notna(d) and str(d) not in ("", "none")
    }
    ordered = [d for d in DISCRETIZATION_ORDER if d in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _get_run_counts(df: pd.DataFrame) -> np.ndarray | None:
    """Return per-row run counts from ``n_runs`` (preferred) or ``n_folds``."""
    if "n_runs" in df.columns:
        return df["n_runs"].to_numpy(dtype=float)
    if "n_folds" in df.columns:
        return df["n_folds"].to_numpy(dtype=float)
    return None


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
    if complexity_col not in df.columns or accuracy_col not in df.columns:
        return df.iloc[0:0].copy()

    valid = df.dropna(subset=[complexity_col, accuracy_col]).copy()
    if valid.empty:
        return valid

    comp_vals = pd.to_numeric(valid[complexity_col], errors="coerce").to_numpy(
        dtype=float
    )
    acc_vals = pd.to_numeric(valid[accuracy_col], errors="coerce").to_numpy(
        dtype=float
    )
    valid_mask = np.isfinite(comp_vals) & (comp_vals > 0.0) & np.isfinite(acc_vals)
    valid = valid.loc[valid_mask]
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
    """Combine within-configuration run stds and between-configuration variance.

    When ``counts`` (per-configuration ``n_runs``/``n_folds``) is provided,
    computes the exact pooled sample standard deviation (``ddof=1``) across all
    underlying runs using the law of total variance:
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


def _is_vertical_mask(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask identifying vertical positional encoding rows."""
    return df["encoding"].isin(VERTICAL_ENCODINGS)


def _is_on_frontier_mask(
    sub_df: pd.DataFrame,
    frontier_coords: list[tuple[float, float]],
    complexity_col: str,
) -> np.ndarray:
    """Return boolean mask for rows matching any ``(complexity, acc)`` frontier coordinate."""
    if sub_df.empty or not frontier_coords:
        return np.zeros(len(sub_df), dtype=bool)
    xs = sub_df[complexity_col].to_numpy(dtype=float)
    ys = sub_df["accuracy_reject_as_wrong_mean"].to_numpy(dtype=float)
    mask = np.zeros(len(sub_df), dtype=bool)
    for fx, fy in frontier_coords:
        mask |= np.isclose(xs, fx, rtol=0.0, atol=1e-12) & np.isclose(
            ys, fy, rtol=0.0, atol=1e-12
        )
    return mask


def _format_log_tick(val: float, _pos: int) -> str:
    """Format log-scale ticks as clean human-readable numbers."""
    if val <= 0.0:
        return ""
    if val >= 1.0:
        rounded = round(val)
        if abs(val - rounded) < 1e-6:
            return f"{int(rounded):,}"
    return f"{val:g}"


def _resolve_pareto_complexity_col(
    df: pd.DataFrame,
    complexity_col: str | None,
) -> str:
    """Choose ``description_length_mean`` when available and populated, else ``n_states_mean``."""
    if complexity_col is not None:
        if complexity_col not in df.columns:
            raise ValueError(f"Requested complexity_col {complexity_col!r} not in CSV.")
        return complexity_col
    if "description_length_mean" in df.columns:
        vals = pd.to_numeric(df["description_length_mean"], errors="coerce").to_numpy(
            dtype=float
        )
        if np.any(np.isfinite(vals) & (vals > 0.0)):
            return "description_length_mean"
    return "n_states_mean"


def _format_pareto_complexity(value: float, complexity_col: str) -> str:
    """Format complexity value compactly for Pareto point annotations."""
    if complexity_col == "description_length_mean":
        return f"{round(value)}b"
    return f"{value:.1f} st"


def _format_pareto_point_label(
    row: pd.Series,
    kind: str,
    complexity_col: str,
) -> str:
    """Build a neutral descriptive label for a key Pareto point."""
    acc = float(row["accuracy_reject_as_wrong_mean"])
    comp_str = _format_pareto_complexity(float(row[complexity_col]), complexity_col)

    if kind == "dt_discretized":
        bins_val = row["n_bins"] if "n_bins" in row.index else np.nan
        prefix = f"DT L={int(bins_val)}" if pd.notna(bins_val) else "DT"
        return f"{prefix} ({acc:.1%}, {comp_str})"

    enc_short_map = {
        "binary": "bin",
        "gray": "gray",
        "symbolic": "sym",
        "vertical_tuple": "v-tup",
        "vertical_flat": "v-flat",
    }
    raw_enc = str(row["encoding"])
    enc_tag = enc_short_map.get(raw_enc, raw_enc[:6])

    if kind == "vertical":
        base_val = row["base"] if "base" in row.index else np.nan
        prec_val = row["precision"] if "precision" in row.index else np.nan
        if pd.notna(prec_val) and pd.notna(base_val):
            if int(base_val) == 2:
                prefix = f"{enc_tag} p={int(prec_val)}"
            else:
                prefix = f"{enc_tag} b={int(base_val)} p={int(prec_val)}"
        elif pd.notna(prec_val):
            prefix = f"{enc_tag} p={int(prec_val)}"
        else:
            prefix = enc_tag
        return f"{prefix} ({acc:.1%}, {comp_str})"

    # Horizontal Pareto point
    bins_val = row["n_bins"] if "n_bins" in row.index else np.nan
    prefix = f"{enc_tag} L={int(bins_val)}" if pd.notna(bins_val) else enc_tag
    return f"{prefix} ({acc:.1%}, {comp_str})"


def _sample_polyline_obstacles(
    frontiers: Sequence[pd.DataFrame],
    complexity_col: str,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    n_samples_per_seg: int = 12,
) -> np.ndarray:
    """Sample normalized ``(x_norm, y_norm)`` points along frontier polylines."""
    x_lo_t = float(np.log10(max(x_lim[0], 1e-9)))
    x_hi_t = float(np.log10(max(x_lim[1], 1e-9)))
    x_span = max(x_hi_t - x_lo_t, 1e-9)
    y_span = max(y_lim[1] - y_lim[0], 1e-9)

    sampled: list[tuple[float, float]] = []
    for f_df in frontiers:
        if len(f_df) < 2:
            continue
        xs = np.log10(
            np.maximum(f_df[complexity_col].to_numpy(dtype=float), 1e-9)
        )
        ys = f_df["accuracy_reject_as_wrong_mean"].to_numpy(dtype=float)
        xs_n = (xs - x_lo_t) / x_span
        ys_n = (ys - y_lim[0]) / y_span
        for i in range(len(xs_n) - 1):
            for t in np.linspace(0.0, 1.0, n_samples_per_seg):
                sampled.append(
                    (
                        float(xs_n[i] + t * (xs_n[i + 1] - xs_n[i])),
                        float(ys_n[i] + t * (ys_n[i + 1] - ys_n[i])),
                    )
                )
    if not sampled:
        return np.empty((0, 2), dtype=float)
    return np.asarray(sampled, dtype=float)


def _choose_pareto_annotation_box(
    anchor_x: float,
    anchor_y: float,
    label_text: str,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    pts_norm: np.ndarray,
    frontier_norm: np.ndarray,
    placed_boxes: list[tuple[float, float, float, float]],
    raw_y_norm: float | None = None,
) -> tuple[float, float, str, str]:
    """Select an anti-overlap ``(x_text, y_text, ha, va)`` in axes-fraction coordinates.

    Avoids panel edges, scatter markers, Pareto frontier segments, the
    ``DT (Raw)`` reference line, and previously placed annotation boxes.
    """
    x_lo_t = float(np.log10(max(x_lim[0], 1e-9)))
    x_hi_t = float(np.log10(max(x_lim[1], 1e-9)))
    x_span = max(x_hi_t - x_lo_t, 1e-9)
    y_span = max(y_lim[1] - y_lim[0], 1e-9)

    ax_x = (float(np.log10(max(anchor_x, 1e-9))) - x_lo_t) / x_span
    ax_y = (anchor_y - y_lim[0]) / y_span

    # Estimate single-line box footprint in normalized axes coordinates.
    box_w = min(0.50, max(0.26, 0.015 * len(label_text) + 0.045))
    box_h = 0.075

    # Build a rich candidate set fanning out around the anchor point.
    candidates: list[tuple[float, float, str, str]] = [
        # Below-right / below-left / below-center at progressive distances
        (0.04, -0.10, "left", "top"),
        (0.06, -0.19, "left", "top"),
        (0.08, -0.28, "left", "top"),
        (0.10, -0.38, "left", "top"),
        (0.12, -0.50, "left", "top"),
        (0.16, -0.14, "left", "top"),
        (0.22, -0.24, "left", "top"),
        (0.22, -0.36, "left", "top"),
        (-0.04, -0.10, "right", "top"),
        (-0.06, -0.19, "right", "top"),
        (-0.08, -0.28, "right", "top"),
        (-0.10, -0.38, "right", "top"),
        (-0.12, -0.50, "right", "top"),
        (-0.16, -0.14, "right", "top"),
        (-0.22, -0.24, "right", "top"),
        (-0.22, -0.36, "right", "top"),
        (0.0, -0.13, "center", "top"),
        (0.0, -0.24, "center", "top"),
        (0.0, -0.36, "center", "top"),
        # Left / right horizontal offsets
        (0.07, 0.0, "left", "center"),
        (0.14, 0.0, "left", "center"),
        (0.22, -0.04, "left", "center"),
        (-0.07, 0.0, "right", "center"),
        (-0.14, 0.0, "right", "center"),
        (-0.22, -0.04, "right", "center"),
        # Above offsets (when anchor is lower than top edge)
        (0.04, 0.08, "left", "bottom"),
        (0.08, 0.16, "left", "bottom"),
        (-0.04, 0.08, "right", "bottom"),
        (-0.08, 0.16, "right", "bottom"),
        (0.0, 0.09, "center", "bottom"),
        # Fallback lower-quadrant open spaces for crowded top corners
        (0.05, -0.62, "left", "top"),
        (-0.05, -0.62, "right", "top"),
        (0.28, -0.50, "left", "top"),
        (-0.28, -0.50, "right", "top"),
    ]

    best_score = -np.inf
    best_choice: tuple[float, float, str, str] = (
        min(0.95, max(0.05, ax_x + 0.05)),
        min(0.90, max(0.10, ax_y - 0.15)),
        "left",
        "top",
    )
    best_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    for dx_n, dy_n, ha, va in candidates:
        tx = ax_x + dx_n
        ty = ax_y + dy_n
        if ha == "left":
            x0, x1 = tx, tx + box_w
        elif ha == "right":
            x0, x1 = tx - box_w, tx
        else:
            x0, x1 = tx - box_w / 2.0, tx + box_w / 2.0

        if va == "bottom":
            y0, y1 = ty, ty + box_h
        elif va == "top":
            y0, y1 = ty - box_h, ty
        else:
            y0, y1 = ty - box_h / 2.0, ty + box_h / 2.0

        # Penalize boxes extending outside plot bounds.
        out_penalty = 0.0
        if x0 < 0.02:
            out_penalty += 120.0 + (0.02 - x0) * 200.0
        if x1 > 0.98:
            out_penalty += 120.0 + (x1 - 0.98) * 200.0
        if y0 < 0.03:
            out_penalty += 120.0 + (0.03 - y0) * 200.0
        if y1 > 0.96:
            out_penalty += 140.0 + (y1 - 0.96) * 200.0

        # Heavily penalize overlap with previously placed boxes.
        box_penalty = 0.0
        for px0, py0, px1, py1 in placed_boxes:
            ox = max(0.0, min(x1, px1) - max(x0, px0) + 0.025)
            oy = max(0.0, min(y1, py1) - max(y0, py0) + 0.025)
            if ox > 0.0 and oy > 0.0:
                box_penalty += ox * oy * 160.0 + 45.0

        # Penalize scatter markers inside or very close to the box.
        pt_margin = 0.030
        if len(pts_norm) > 0:
            dx_d = np.maximum(
                0.0,
                np.maximum(
                    (x0 - pt_margin) - pts_norm[:, 0],
                    pts_norm[:, 0] - (x1 + pt_margin),
                ),
            )
            dy_d = np.maximum(
                0.0,
                np.maximum(
                    (y0 - pt_margin) - pts_norm[:, 1],
                    pts_norm[:, 1] - (y1 + pt_margin),
                ),
            )
            pt_dists = np.hypot(dx_d, dy_d)
            pts_inside = int(np.sum(pt_dists == 0.0))
            min_pt_dist = float(np.min(pt_dists))
        else:
            pts_inside = 0
            min_pt_dist = 1.0

        # Penalize covering Pareto frontier segments.
        f_margin = 0.018
        if len(frontier_norm) > 0:
            fdx = np.maximum(
                0.0,
                np.maximum(
                    (x0 - f_margin) - frontier_norm[:, 0],
                    frontier_norm[:, 0] - (x1 + f_margin),
                ),
            )
            fdy = np.maximum(
                0.0,
                np.maximum(
                    (y0 - f_margin) - frontier_norm[:, 1],
                    frontier_norm[:, 1] - (y1 + f_margin),
                ),
            )
            f_dists = np.hypot(fdx, fdy)
            f_hits = int(np.sum(f_dists == 0.0))
        else:
            f_hits = 0

        # Avoid straddling the DT (Raw) horizontal reference line when clear space exists.
        raw_line_penalty = 0.0
        if raw_y_norm is not None and (y0 - 0.015) <= raw_y_norm <= (y1 + 0.015):
            raw_line_penalty = 10.0

        arrow_len = float(np.hypot(dx_n, dy_n))
        score = (
            min_pt_dist * 3.0
            - pts_inside * 6.0
            - f_hits * 4.5
            - out_penalty
            - box_penalty
            - raw_line_penalty
            - arrow_len * 1.4
        )
        if score > best_score:
            best_score = score
            best_choice = (tx, ty, ha, va)
            best_box = (x0, y0, x1, y1)

    placed_boxes.append(best_box)
    return best_choice


def _place_dt_raw_line_label(
    ax: Axes,
    raw_acc: float,
    y_lim: tuple[float, float],
    pts_norm: np.ndarray,
    placed_boxes: list[tuple[float, float, float, float]],
    color: str,
) -> None:
    """Place a discrete ``DT Raw: XX.X%`` label along the DT (Raw) reference line."""
    label = f"DT Raw: {raw_acc:.1%}"
    y_span = max(y_lim[1] - y_lim[0], 1e-9)
    raw_y_norm = (raw_acc - y_lim[0]) / y_span
    box_w = 0.20
    box_h = 0.055

    # Evaluate right-edge vs left-edge, slightly above vs slightly below the line.
    candidates: list[tuple[float, float, str, str]] = [
        (0.985, raw_y_norm + 0.014, "right", "bottom"),
        (0.985, raw_y_norm - 0.014, "right", "top"),
        (0.015, raw_y_norm + 0.014, "left", "bottom"),
        (0.015, raw_y_norm - 0.014, "left", "top"),
    ]
    best_score = -np.inf
    best_cand = candidates[0]
    best_box = (0.785, raw_y_norm + 0.014, 0.985, raw_y_norm + 0.014 + box_h)

    for tx, ty, ha, va in candidates:
        x0 = tx - box_w if ha == "right" else tx
        x1 = x0 + box_w
        y0 = ty if va == "bottom" else ty - box_h
        y1 = y0 + box_h

        out_pen = 0.0
        if y0 < 0.02 or y1 > 0.98:
            out_pen += 80.0

        pts_near = 0
        if len(pts_norm) > 0:
            dx_d = np.maximum(
                0.0, np.maximum((x0 - 0.02) - pts_norm[:, 0], pts_norm[:, 0] - (x1 + 0.02))
            )
            dy_d = np.maximum(
                0.0, np.maximum((y0 - 0.02) - pts_norm[:, 1], pts_norm[:, 1] - (y1 + 0.02))
            )
            pts_near = int(np.sum(np.hypot(dx_d, dy_d) == 0.0))

        # Slight preference for right edge & above the line when equally clear.
        tie_pref = (0.3 if ha == "right" else 0.0) + (0.1 if va == "bottom" else 0.0)
        score = -pts_near * 8.0 - out_pen + tie_pref
        if score > best_score:
            best_score = score
            best_cand = (tx, ty, ha, va)
            best_box = (x0, y0, x1, y1)

    tx, ty, ha, va = best_cand
    ax.text(
        tx,
        ty,
        label,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=7.8,
        fontweight="bold",
        color=color,
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.80,
        },
        zorder=7,
    )
    placed_boxes.append(best_box)


def plot_pareto_complexity_accuracy(
    df: pd.DataFrame,
    output_path: Path,
    *,
    complexity_col: str | None = None,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> Path:
    """Generate Plot 1: Pareto complexity vs. accuracy scatter plot.

    Uses ``description_length_mean`` (bits, log scale) by default when present
    and populated, falling back to ``n_states_mean``. Separates discretization
    strategies into distinct rows (never silently merging ``uniform`` and
    ``quantile``), filters ``feature_order`` explicitly, distinguishes multiple
    Alergia ``eps`` values, and omits test-selected ``Best ...`` labels to
    prevent selection bias.
    """
    work, selected_fo, _ = _prepare_stratified_df(
        df,
        feature_order=feature_order,
        discretization=discretization,
        alergia_eps=alergia_eps,
        filter_feature_order_to_single=True,
    )
    comp_col = _resolve_pareto_complexity_col(work, complexity_col)

    comp_vals = pd.to_numeric(work[comp_col], errors="coerce").to_numpy(dtype=float)
    acc_vals = pd.to_numeric(
        work["accuracy_reject_as_wrong_mean"], errors="coerce"
    ).to_numpy(dtype=float)
    valid_scatter = work.loc[
        np.isfinite(comp_vals) & (comp_vals > 0.0) & np.isfinite(acc_vals)
    ].copy()

    datasets = list(dict.fromkeys(work["dataset"].astype(str)))
    discs = (
        ordered_discretizations(
            work.loc[work["learner"] != "decision_tree_raw", "discretization"]
            .astype(str)
            .tolist()
        )
        if "discretization" in work.columns
        else []
    )
    row_discs: list[str | None] = list(discs) if discs else [None]

    all_learner_keys = ordered_learners(valid_scatter["learner_key"].astype(str).tolist())
    style_overrides = _alergia_style_map(all_learner_keys)
    has_vertical_any = bool(
        _is_vertical_mask(
            valid_scatter[valid_scatter["learner"].isin(AUTOMATA_LEARNERS)]
        ).any()
    )
    has_raw_dt = bool((work["learner"] == "decision_tree_raw").any())

    n_rows = len(row_discs)
    n_cols = len(datasets)
    x_label = (
        "Description Length (bits, log scale)"
        if comp_col == "description_length_mean"
        else "Model Complexity (States / Tree Nodes, log scale)"
    )

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(6.2 * n_cols, max(4.8, 4.4 * n_rows)),
            squeeze=False,
        )

        for row_idx, disc_val in enumerate(row_discs):
            for col_idx, dataset in enumerate(datasets):
                ax: Axes = axes_grid[row_idx, col_idx]
                ax.set_xscale("log")
                _style_grid(ax, axis="both")

                if disc_val is not None:
                    sub = valid_scatter[
                        (valid_scatter["dataset"] == dataset)
                        & (
                            (valid_scatter["discretization"] == disc_val)
                            | (valid_scatter["learner"] == "decision_tree_raw")
                        )
                    ].copy()
                else:
                    sub = valid_scatter[valid_scatter["dataset"] == dataset].copy()

                automata_sub = sub[sub["learner"].isin(AUTOMATA_LEARNERS)]
                vert_mask_auto = _is_vertical_mask(automata_sub)
                has_vertical_ds = bool(vert_mask_auto.any())

                horiz_automata = automata_sub[~vert_mask_auto]
                vert_automata = automata_sub[vert_mask_auto]

                pareto_horiz = compute_pareto_frontier(
                    horiz_automata, complexity_col=comp_col
                )
                pareto_vert = (
                    compute_pareto_frontier(vert_automata, complexity_col=comp_col)
                    if has_vertical_ds
                    else pd.DataFrame(columns=automata_sub.columns)
                )

                if len(pareto_horiz) >= 2:
                    ax.plot(
                        pareto_horiz[comp_col],
                        pareto_horiz["accuracy_reject_as_wrong_mean"],
                        color="#1B4F72",
                        linestyle="-",
                        linewidth=1.8,
                        alpha=0.85,
                        zorder=2,
                    )
                if has_vertical_ds and len(pareto_vert) >= 2:
                    ax.plot(
                        pareto_vert[comp_col],
                        pareto_vert["accuracy_reject_as_wrong_mean"],
                        color="#6A4C93",
                        linestyle="--",
                        linewidth=1.8,
                        alpha=0.85,
                        zorder=2,
                    )

                frontier_coords: list[tuple[float, float]] = []
                for p_df in (pareto_horiz, pareto_vert):
                    if not p_df.empty:
                        frontier_coords.extend(
                            zip(
                                p_df[comp_col].to_numpy(dtype=float).tolist(),
                                p_df["accuracy_reject_as_wrong_mean"]
                                .to_numpy(dtype=float)
                                .tolist(),
                                strict=True,
                            )
                        )

                # Horizontal accuracy reference line for raw Decision Tree baseline.
                dt_raw = work[
                    (work["dataset"] == dataset)
                    & (work["learner"] == "decision_tree_raw")
                ]
                raw_accs: list[float] = []
                if not dt_raw.empty:
                    raw_acc = float(dt_raw["accuracy_reject_as_wrong_mean"].iloc[0])
                    if np.isfinite(raw_acc):
                        raw_style = get_learner_style("decision_tree_raw")
                        ax.axhline(
                            raw_acc,
                            color=raw_style.color,
                            linestyle=":",
                            linewidth=1.35,
                            alpha=0.75,
                            zorder=1,
                        )
                        raw_accs.append(raw_acc)

                for learner_key in ordered_learners(
                    sub["learner_key"].astype(str).tolist()
                ):
                    lsub = sub[sub["learner_key"] == learner_key]
                    style = _resolve_style(learner_key, style_overrides)
                    is_automaton = _is_automaton_key(learner_key)

                    if has_vertical_ds and is_automaton:
                        on_frontier = _is_on_frontier_mask(
                            lsub, frontier_coords, comp_col
                        )
                        groups: tuple[tuple[pd.DataFrame, float, int], ...] = (
                            (lsub.loc[~on_frontier], 0.45, max(2, style.zorder - 1)),
                            (lsub.loc[on_frontier], 0.95, style.zorder + 1),
                        )
                    else:
                        default_alpha = 1.0 if style.hollow else 0.92
                        groups = ((lsub, default_alpha, style.zorder),)

                    for gsub, alpha_val, z_val in groups:
                        if gsub.empty:
                            continue
                        if style.hollow:
                            ax.scatter(
                                gsub[comp_col],
                                gsub["accuracy_reject_as_wrong_mean"],
                                s=style.scatter_size,
                                marker=style.marker,
                                facecolors="none",
                                edgecolors=style.color,
                                linewidths=1.8,
                                alpha=alpha_val,
                                zorder=z_val,
                            )
                        else:
                            edge_color = (
                                "#222222"
                                if learner_key in DECISION_TREE_LEARNERS
                                else "white"
                            )
                            edge_width = (
                                0.8 if learner_key in DECISION_TREE_LEARNERS else 0.6
                            )
                            ax.scatter(
                                gsub[comp_col],
                                gsub["accuracy_reject_as_wrong_mean"],
                                s=style.scatter_size,
                                marker=style.marker,
                                color=style.color,
                                edgecolors=edge_color,
                                linewidths=edge_width,
                                alpha=alpha_val,
                                zorder=z_val,
                            )

                pos_x = sub[comp_col].to_numpy(dtype=float)
                pos_x = pos_x[np.isfinite(pos_x) & (pos_x > 0.0)]
                if pos_x.size > 0:
                    log_min = float(np.log10(np.min(pos_x)))
                    log_max = float(np.log10(np.max(pos_x)))
                    log_pad = max(0.12, (log_max - log_min) * 0.08)
                    x_lim = (10.0 ** (log_min - log_pad), 10.0 ** (log_max + log_pad))
                else:
                    x_lim = (1.0, 100.0)
                ax.set_xlim(*x_lim)
                ax.xaxis.set_major_formatter(FuncFormatter(_format_log_tick))

                y_values = (
                    sub["accuracy_reject_as_wrong_mean"].dropna().to_numpy(dtype=float).tolist()
                    + raw_accs
                )
                if y_values:
                    y_min = min(y_values)
                    y_max = max(y_values)
                    y_pad = max(0.015, (y_max - y_min) * 0.14)
                    y_lim = (max(0.0, y_min - y_pad), min(1.03, y_max + y_pad))
                else:
                    y_lim = (0.0, 1.03)
                ax.set_ylim(*y_lim)

                # Build normalized obstacle coordinates for anti-overlap annotations.
                x_lo_t = float(np.log10(max(x_lim[0], 1e-9)))
                x_hi_t = float(np.log10(max(x_lim[1], 1e-9)))
                x_span_t = max(x_hi_t - x_lo_t, 1e-9)
                y_span_t = max(y_lim[1] - y_lim[0], 1e-9)
                raw_xy = (
                    sub[[comp_col, "accuracy_reject_as_wrong_mean"]]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                if len(raw_xy) > 0:
                    pts_norm = np.column_stack(
                        [
                            (np.log10(np.maximum(raw_xy[:, 0], 1e-9)) - x_lo_t)
                            / x_span_t,
                            (raw_xy[:, 1] - y_lim[0]) / y_span_t,
                        ]
                    )
                else:
                    pts_norm = np.empty((0, 2), dtype=float)

                frontier_norm = _sample_polyline_obstacles(
                    [pareto_horiz, pareto_vert] if has_vertical_ds else [pareto_horiz],
                    comp_col,
                    x_lim,
                    y_lim,
                )
                placed_boxes: list[tuple[float, float, float, float]] = []

                # Discrete label on DT (Raw) horizontal reference line.
                raw_y_norm: float | None = None
                if raw_accs:
                    raw_acc_val = raw_accs[0]
                    raw_y_norm = (raw_acc_val - y_lim[0]) / y_span_t
                    _place_dt_raw_line_label(
                        ax,
                        raw_acc=raw_acc_val,
                        y_lim=y_lim,
                        pts_norm=pts_norm,
                        placed_boxes=placed_boxes,
                        color="#A63603",
                    )

                # Annotate at most 3 neutral descriptive key points per panel:
                # 1. Last point (highest accuracy) of Horizontal Pareto frontier
                # 2. Last point (highest accuracy) of Vertical Pareto frontier
                # 3. Highest-accuracy DT (Discretized) point
                key_targets: list[tuple[pd.Series, str, str, str]] = []
                if not pareto_horiz.empty:
                    key_targets.append(
                        (pareto_horiz.iloc[-1], "horizontal", "#1B4F72", "#1B4F72")
                    )
                if has_vertical_ds and not pareto_vert.empty:
                    vert_row = pareto_vert.iloc[-1]
                    dup_horiz = (
                        not pareto_horiz.empty
                        and np.isclose(
                            float(vert_row[comp_col]),
                            float(pareto_horiz.iloc[-1][comp_col]),
                            atol=1e-12,
                        )
                        and np.isclose(
                            float(vert_row["accuracy_reject_as_wrong_mean"]),
                            float(
                                pareto_horiz.iloc[-1]["accuracy_reject_as_wrong_mean"]
                            ),
                            atol=1e-12,
                        )
                    )
                    if not dup_horiz:
                        key_targets.append(
                            (vert_row, "vertical", "#6A4C93", "#6A4C93")
                        )

                dt_disc_sub = sub[sub["learner"] == "decision_tree_discretized"]
                if not dt_disc_sub.empty:
                    dt_disc_pareto = compute_pareto_frontier(
                        dt_disc_sub, complexity_col=comp_col
                    )
                    if not dt_disc_pareto.empty:
                        key_targets.append(
                            (
                                dt_disc_pareto.iloc[-1],
                                "dt_discretized",
                                "#8E3B6E",
                                "#CC79A7",
                            )
                        )

                for target_row, kind, text_color, border_color in key_targets:
                    ax_pt_x = float(target_row[comp_col])
                    ax_pt_y = float(target_row["accuracy_reject_as_wrong_mean"])
                    label_txt = _format_pareto_point_label(
                        target_row, kind=kind, complexity_col=comp_col
                    )
                    tx, ty, ha, va = _choose_pareto_annotation_box(
                        anchor_x=ax_pt_x,
                        anchor_y=ax_pt_y,
                        label_text=label_txt,
                        x_lim=x_lim,
                        y_lim=y_lim,
                        pts_norm=pts_norm,
                        frontier_norm=frontier_norm,
                        placed_boxes=placed_boxes,
                        raw_y_norm=raw_y_norm,
                    )
                    ax.annotate(
                        label_txt,
                        xy=(ax_pt_x, ax_pt_y),
                        xycoords="data",
                        xytext=(tx, ty),
                        textcoords="axes fraction",
                        ha=ha,
                        va=va,
                        fontsize=7.7,
                        fontweight="bold",
                        color=text_color,
                        bbox={
                            "boxstyle": "round,pad=0.22",
                            "facecolor": "white",
                            "edgecolor": border_color,
                            "alpha": 0.92,
                            "linewidth": 0.75,
                        },
                        arrowprops={
                            "arrowstyle": "->",
                            "color": border_color,
                            "lw": 0.75,
                            "alpha": 0.85,
                            "connectionstyle": "arc3,rad=0.10",
                            "shrinkA": 2,
                            "shrinkB": 5,
                        },
                        zorder=8,
                    )

                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
                if row_idx == 0:
                    ax.set_title(format_dataset_title(dataset), pad=10)
                if row_idx == n_rows - 1:
                    ax.set_xlabel(x_label)
                if col_idx == 0:
                    row_prefix = (
                        f"{format_discretization_label(disc_val)}\n"
                        if disc_val is not None and n_rows > 1
                        else ""
                    )
                    ax.set_ylabel(f"{row_prefix}Test Accuracy (Reject = Wrong)")

        handles: list[Line2D] = []
        for learner_key in all_learner_keys:
            style = _resolve_style(learner_key, style_overrides)
            mfc = "none" if style.hollow else style.color
            mec = (
                style.color
                if style.hollow
                else ("#222222" if learner_key in DECISION_TREE_LEARNERS else "white")
            )
            ms = 9.5 if learner_key == "decision_tree_raw" else 7.2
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
                linewidth=1.8,
                label=(
                    "Horizontal Pareto"
                    if has_vertical_any
                    else "Automata Pareto Frontier"
                ),
            )
        )
        if has_vertical_any:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#6A4C93",
                    linestyle="--",
                    linewidth=1.8,
                    label="Vertical Pareto",
                )
            )
        if has_raw_dt:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=get_learner_style("decision_tree_raw").color,
                    linestyle=":",
                    linewidth=1.4,
                    label="DT (Raw) Accuracy Ref.",
                )
            )

        subtitle_parts: list[str] = []
        if selected_fo is not None:
            subtitle_parts.append(f"feature_order={selected_fo}")
        if len(row_discs) == 1 and row_discs[0] is not None:
            subtitle_parts.append(f"discretization={row_discs[0]}")
        subtitle = f" ({', '.join(subtitle_parts)})" if subtitle_parts else ""
        fig.suptitle(
            f"Complexity vs. Accuracy Pareto Trade-off: Automata vs. Decision Trees{subtitle}",
            y=0.985,
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(len(handles), 4),
            columnspacing=1.3,
            handletextpad=0.5,
        )
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.935))
        _save_figure(fig, output_path)
    return output_path


def plot_encoding_comparison(
    df: pd.DataFrame,
    output_path: Path,
    *,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> Path:
    """Generate Plot 2: Grouped bars comparing binary, gray, and symbolic encodings.

    When ``description_length_mean`` is available, renders a 3-row layout:
        - Row 1: Mean Test Accuracy (``accuracy_reject_as_wrong_mean``)
        - Row 2: Mean Description Length in bits (``description_length_mean``)
        - Row 3: Mean Automaton Size in states (``n_states_mean``)

    Falls back to a 2-row layout (Accuracy + States) when
    ``description_length_mean`` is absent. Separates discretization strategies
    into distinct columns (never averaging ``uniform`` and ``quantile``),
    filters ``feature_order`` explicitly, and separates distinct Alergia
    ``eps`` values along the learner axis.
    """
    work, selected_fo, _ = _prepare_stratified_df(
        df,
        feature_order=feature_order,
        discretization=discretization,
        alergia_eps=alergia_eps,
        filter_feature_order_to_single=True,
    )
    enc_df = work[work["encoding"].isin(ENCODING_ORDER)].copy()
    if enc_df.empty:
        raise ValueError(
            "No rows with encoding in ('binary', 'gray', 'symbolic') found."
        )

    has_dl = (
        "description_length_mean" in enc_df.columns
        and pd.to_numeric(enc_df["description_length_mean"], errors="coerce")
        .notna()
        .any()
    )
    n_rows = 3 if has_dl else 2

    datasets = list(dict.fromkeys(enc_df["dataset"].astype(str)))
    discs = (
        ordered_discretizations(enc_df["discretization"].astype(str).tolist())
        if "discretization" in enc_df.columns
        else []
    )
    panel_specs: list[tuple[str, str | None]] = (
        [(ds, d) for ds in datasets for d in discs]
        if discs
        else [(ds, None) for ds in datasets]
    )
    panel_specs = [
        (ds, d)
        for ds, d in panel_specs
        if not enc_df[
            (enc_df["dataset"] == ds)
            & (True if d is None else enc_df["discretization"] == d)
        ].empty
    ]
    n_cols = len(panel_specs)
    encodings = [enc for enc in ENCODING_ORDER if enc in set(enc_df["encoding"])]
    n_enc = len(encodings)
    all_keys = ordered_learners(enc_df["learner_key"].astype(str).tolist())
    style_overrides = _alergia_style_map(all_keys)

    fig_height = 10.6 if has_dl else 7.8
    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(max(5.2, 4.8 * n_cols), fig_height),
            squeeze=False,
        )

        bar_width = 0.72 / max(n_enc, 1)

        for col_idx, (dataset, disc_val) in enumerate(panel_specs):
            sub = enc_df[enc_df["dataset"] == dataset]
            if disc_val is not None:
                sub = sub[sub["discretization"] == disc_val]
            learners = ordered_learners(sub["learner_key"].astype(str).tolist())
            x_positions = np.arange(len(learners), dtype=float)

            # Averages strictly over n_bins within a fixed (dataset, discretization,
            # feature_order, learner/eps, encoding) slice.
            agg_kwargs: dict[str, tuple[str, str]] = {
                "acc_mean": ("accuracy_reject_as_wrong_mean", "mean"),
                "states_mean": ("n_states_mean", "mean"),
            }
            if has_dl:
                agg_kwargs["dl_mean"] = ("description_length_mean", "mean")
            grouped = sub.groupby(["learner_key", "encoding"], as_index=False).agg(
                **agg_kwargs
            )

            ax_acc: Axes = axes_grid[0, col_idx]
            ax_dl: Axes | None = axes_grid[1, col_idx] if has_dl else None
            ax_states: Axes = axes_grid[2 if has_dl else 1, col_idx]
            col_axes = [ax for ax in (ax_acc, ax_dl, ax_states) if ax is not None]
            for ax in col_axes:
                _style_grid(ax, axis="y")

            acc_vals_all: list[float] = []
            dl_vals_all: list[float] = []
            state_vals_all: list[float] = []

            for enc_idx, enc in enumerate(encodings):
                label, color = ENCODING_STYLES.get(
                    enc, (enc.title(), FALLBACK_COLORS[enc_idx % len(FALLBACK_COLORS)])
                )
                offset = (enc_idx - (n_enc - 1) / 2.0) * bar_width

                acc_heights: list[float] = []
                dl_heights: list[float] = []
                state_heights: list[float] = []
                for learner_key in learners:
                    match = grouped[
                        (grouped["learner_key"] == learner_key)
                        & (grouped["encoding"] == enc)
                    ]
                    acc_val = (
                        float(match["acc_mean"].iloc[0]) if not match.empty else np.nan
                    )
                    st_val = (
                        float(match["states_mean"].iloc[0])
                        if not match.empty
                        else np.nan
                    )
                    acc_heights.append(acc_val)
                    state_heights.append(st_val)
                    if has_dl:
                        dl_val = (
                            float(match["dl_mean"].iloc[0])
                            if not match.empty
                            else np.nan
                        )
                        dl_heights.append(dl_val)

                acc_vals_all.extend(v for v in acc_heights if np.isfinite(v))
                dl_vals_all.extend(v for v in dl_heights if np.isfinite(v))
                state_vals_all.extend(v for v in state_heights if np.isfinite(v))

                ax_acc.bar(
                    x_positions + offset,
                    acc_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    label=label if col_idx == 0 else None,
                    zorder=3,
                )
                if ax_dl is not None:
                    ax_dl.bar(
                        x_positions + offset,
                        dl_heights,
                        width=bar_width * 0.92,
                        color=color,
                        edgecolor="white",
                        linewidth=0.7,
                        zorder=3,
                    )
                ax_states.bar(
                    x_positions + offset,
                    state_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )

            learner_labels = [
                _resolve_style(lrn, style_overrides).label for lrn in learners
            ]
            for ax in col_axes:
                ax.set_xticks(x_positions)
                ax.set_xticklabels(
                    learner_labels,
                    rotation=15 if len(learners) >= 4 else 0,
                    ha="right" if len(learners) >= 4 else "center",
                )

            if acc_vals_all:
                acc_min = min(acc_vals_all)
                acc_max = max(acc_vals_all)
                lower = max(0.0, np.floor((acc_min - 0.06) * 20.0) / 20.0)
                upper = min(1.04, acc_max + 0.06)
                ax_acc.set_ylim(lower, upper)
            ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

            panel_title = format_dataset_title(dataset)
            if disc_val is not None:
                panel_title = f"{panel_title}\n({format_discretization_label(disc_val)})"
            ax_acc.set_title(panel_title)

            if ax_dl is not None:
                if dl_vals_all:
                    ax_dl.set_ylim(0.0, max(dl_vals_all) * 1.15)
                ax_dl.yaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{round(v):,}" if v >= 0 else "")
                )

            if state_vals_all:
                ax_states.set_ylim(0.0, max(state_vals_all) * 1.15)
            ax_states.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{round(v):,}" if v >= 0 else "")
            )

            ax_states.set_xlabel("Learner")
            if col_idx == 0:
                ax_acc.set_ylabel("Mean Test Accuracy\n(Reject = Wrong)")
                if ax_dl is not None:
                    ax_dl.set_ylabel("Mean Description Length\n(bits)")
                ax_states.set_ylabel("Mean Automaton Size\n(Number of States)")

        handles, labels = axes_grid[0, 0].get_legend_handles_labels()
        fo_suffix = f", feature_order={selected_fo}" if selected_fo is not None else ""
        fig.suptitle(
            f"Encoding Comparison Across Learners (Mean over n_bins{fo_suffix})",
            y=0.99 if has_dl else 0.985,
        )
        fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96 if has_dl else 0.945),
            ncol=len(handles),
            title=None,
            columnspacing=1.8,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925 if has_dl else 0.90))
        _save_figure(fig, output_path)
    return output_path


def plot_n_bins_effect(
    df: pd.DataFrame,
    output_path: Path,
    *,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> Path:
    """Generate Plot 3: Effect of ``n_bins`` on accuracy (±std) and rejection rate.

    Separates discretization strategies into distinct panels (never averaging
    ``uniform`` and ``quantile``), filters ``feature_order`` explicitly, and
    separates distinct Alergia ``eps`` values into distinct curves.
    """
    work, selected_fo, _ = _prepare_stratified_df(
        df,
        feature_order=feature_order,
        discretization=discretization,
        alergia_eps=alergia_eps,
        filter_feature_order_to_single=True,
    )
    binned_df = work[
        work["n_bins"].notna() & ~work["encoding"].isin(VERTICAL_ENCODINGS)
    ].copy()
    if binned_df.empty:
        raise ValueError("Summary CSV contains no rows with non-null n_bins.")

    binned_df["n_bins_int"] = binned_df["n_bins"].astype(int)
    datasets = list(dict.fromkeys(binned_df["dataset"].astype(str)))
    discs = (
        ordered_discretizations(binned_df["discretization"].astype(str).tolist())
        if "discretization" in binned_df.columns
        else []
    )
    panel_specs: list[tuple[str, str | None]] = (
        [(ds, d) for ds in datasets for d in discs]
        if discs
        else [(ds, None) for ds in datasets]
    )
    panel_specs = [
        (ds, d)
        for ds, d in panel_specs
        if not binned_df[
            (binned_df["dataset"] == ds)
            & (True if d is None else binned_df["discretization"] == d)
        ].empty
    ]
    n_cols = len(panel_specs)
    all_binned_learners = ordered_learners(
        binned_df["learner_key"].astype(str).tolist()
    )
    style_overrides = _alergia_style_map(all_binned_learners)
    has_raw_dt = bool((work["learner"] == "decision_tree_raw").any())

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            2,
            n_cols,
            figsize=(max(5.6, 5.0 * n_cols), 7.6),
            squeeze=False,
        )

        for col_idx, (dataset, disc_val) in enumerate(panel_specs):
            sub = binned_df[binned_df["dataset"] == dataset]
            if disc_val is not None:
                sub = sub[sub["discretization"] == disc_val]
            bins_sorted = sorted(sub["n_bins_int"].unique().tolist())
            x_idx = np.arange(len(bins_sorted), dtype=float)
            bin_to_x = {b: float(i) for i, b in enumerate(bins_sorted)}

            ax_acc: Axes = axes_grid[0, col_idx]
            ax_rej: Axes = axes_grid[1, col_idx]
            _style_grid(ax_acc, axis="both")
            _style_grid(ax_rej, axis="both")

            dt_raw = work[
                (work["dataset"] == dataset)
                & (work["learner"] == "decision_tree_raw")
            ]
            acc_lows: list[float] = []
            acc_highs: list[float] = []
            if not dt_raw.empty:
                raw_acc = float(dt_raw["accuracy_reject_as_wrong_mean"].iloc[0])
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
            ds_learners = ordered_learners(sub["learner_key"].astype(str).tolist())
            for learner_key in ds_learners:
                lsub = sub[sub["learner_key"] == learner_key]
                style = _resolve_style(learner_key, style_overrides)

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
                    counts_arr = _get_run_counts(bsub)
                    valid_acc = np.isfinite(m_arr)
                    if not np.any(valid_acc):
                        continue
                    xs.append(bin_to_x[b])
                    if counts_arr is not None:
                        w_mask = (
                            valid_acc & np.isfinite(counts_arr) & (counts_arr > 0.0)
                        )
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

            panel_title = format_dataset_title(dataset)
            if disc_val is not None:
                panel_title = f"{panel_title}\n({format_discretization_label(disc_val)})"
            ax_acc.set_title(panel_title)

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

        handles: list[Line2D] = []
        for learner_key in all_binned_learners:
            style = _resolve_style(learner_key, style_overrides)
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

        fo_suffix = f" | feature_order={selected_fo}" if selected_fo is not None else ""
        fig.suptitle(
            "Effect of Discretization Granularity (n_bins) on Accuracy & Rejection Rate\n"
            f"(Mean ± Pooled 1 SD over Horizontal Encodings{fo_suffix})",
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


def compute_effective_resolution(df: pd.DataFrame) -> pd.Series:
    """Compute effective per-feature resolution ``L`` for each summary row.

    - Horizontal encodings (``binary``, ``gray``, ``symbolic``): ``L = n_bins``.
    - Vertical encodings (``vertical_tuple``, ``vertical_flat``):
      ``L = base ** precision``.
    - Other rows (e.g., ``raw`` or missing parameters): ``NaN``.
    """
    resolutions = pd.Series(np.nan, index=df.index, dtype=float)

    horiz_mask = df["encoding"].isin(ENCODING_ORDER)
    if horiz_mask.any():
        n_bins_vals = pd.to_numeric(df.loc[horiz_mask, "n_bins"], errors="coerce")
        valid_horiz = n_bins_vals.where(np.isfinite(n_bins_vals) & (n_bins_vals > 0.0))
        resolutions.loc[horiz_mask] = valid_horiz.to_numpy(dtype=float)

    vert_mask = df["encoding"].isin(VERTICAL_ENCODINGS)
    if vert_mask.any() and {"base", "precision"}.issubset(df.columns):
        bases = pd.to_numeric(df.loc[vert_mask, "base"], errors="coerce")
        precs = pd.to_numeric(df.loc[vert_mask, "precision"], errors="coerce")
        valid_vert = (
            np.isfinite(bases)
            & np.isfinite(precs)
            & (bases >= 2.0)
            & (precs >= 1.0)
        )
        vert_res = pd.Series(np.nan, index=bases.index, dtype=float)
        if valid_vert.any():
            with np.errstate(over="ignore"):
                powered = np.power(
                    bases.loc[valid_vert].to_numpy(dtype=float),
                    precs.loc[valid_vert].to_numpy(dtype=float),
                )
            powered = np.where(np.isfinite(powered) & (powered > 0.0), powered, np.nan)
            vert_res.loc[valid_vert] = powered
        resolutions.loc[vert_mask] = vert_res.to_numpy(dtype=float)

    return resolutions


def _build_vertical_vs_horizontal_series_key(row: pd.Series) -> str:
    """Map an automata summary row to its comparison curve series key."""
    enc = str(row["encoding"])
    if enc in VERTICAL_ENCODINGS:
        if "base" in row.index and pd.notna(row["base"]):
            return f"{enc}_b{int(row['base'])}"
        return enc
    return enc


def _get_vertical_vs_horizontal_style(
    series_key: str,
    fallback_idx: int,
) -> ResolutionCurveStyle:
    """Return ``ResolutionCurveStyle`` for a Plot 4 effective-resolution curve."""
    if series_key in VERTICAL_VS_HORIZONTAL_STYLES:
        return VERTICAL_VS_HORIZONTAL_STYLES[series_key]
    match = re.fullmatch(r"(vertical_(?:tuple|flat))_b(\d+)", series_key)
    if match:
        enc_name, base_str = match.group(1), match.group(2)
        prefix = "Vert: Tuple" if enc_name == "vertical_tuple" else "Vert: Flat"
        marker = "^" if enc_name == "vertical_tuple" else "D"
        linestyle = "-" if enc_name == "vertical_tuple" else "-."
        color = FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)]
        return ResolutionCurveStyle(
            label=f"{prefix} (b={base_str})",
            color=color,
            marker=marker,
            linestyle=linestyle,
            zorder=4,
        )
    color = FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)]
    return ResolutionCurveStyle(
        label=series_key.replace("_", " ").title(),
        color=color,
        marker="o",
        linestyle="-",
        zorder=4,
    )


def _choose_compact_rejection_offset(
    anchor_x: float,
    anchor_y: float,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    data_xy: np.ndarray,
    placed_boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, str, str]:
    """Select a compact non-overlapping offset for a ``rej XX%`` callout."""
    x_lo_t = float(np.log10(max(x_lim[0], 1e-9)))
    x_hi_t = float(np.log10(max(x_lim[1], 1e-9)))
    anchor_x_t = float(np.log10(max(anchor_x, 1e-9)))
    data_x_t = np.log10(np.maximum(data_xy[:, 0], 1e-9))

    x_span = max(x_hi_t - x_lo_t, 1e-9)
    y_span = max(y_lim[1] - y_lim[0], 1e-9)
    ax_x = (anchor_x_t - x_lo_t) / x_span
    ax_y = (anchor_y - y_lim[0]) / y_span

    pts_norm = np.column_stack(
        [
            (data_x_t - x_lo_t) / x_span,
            (data_xy[:, 1] - y_lim[0]) / y_span,
        ]
    )

    box_w_norm = 0.145
    box_h_norm = 0.068

    candidates: tuple[tuple[float, float, str, str], ...] = (
        (0.0, 0.045, "center", "bottom"),
        (0.0, -0.050, "center", "top"),
        (0.032, 0.030, "left", "bottom"),
        (-0.032, 0.030, "right", "bottom"),
        (0.032, -0.035, "left", "top"),
        (-0.032, -0.035, "right", "top"),
        (0.042, 0.0, "left", "center"),
        (-0.042, 0.0, "right", "center"),
        (0.0, 0.115, "center", "bottom"),
        (0.0, -0.115, "center", "top"),
        (0.055, 0.085, "left", "bottom"),
        (-0.055, 0.085, "right", "bottom"),
        (0.055, -0.090, "left", "top"),
        (-0.055, -0.090, "right", "top"),
        (-0.020, 0.145, "right", "bottom"),
        (0.020, 0.145, "left", "bottom"),
        (-0.020, -0.145, "right", "top"),
        (0.020, -0.145, "left", "top"),
    )

    best_score = -np.inf
    best_choice: tuple[float, float, str, str] = (0.0, 10.0, "center", "bottom")
    best_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    for dx_n, dy_n, ha, va in candidates:
        if ha == "left":
            x0 = ax_x + dx_n
        elif ha == "right":
            x0 = ax_x + dx_n - box_w_norm
        else:
            x0 = ax_x + dx_n - box_w_norm / 2.0
        x1 = x0 + box_w_norm

        if va == "bottom":
            y0 = ax_y + dy_n
        elif va == "top":
            y0 = ax_y + dy_n - box_h_norm
        else:
            y0 = ax_y + dy_n - box_h_norm / 2.0
        y1 = y0 + box_h_norm

        out_penalty = 0.0
        if x0 < 0.015:
            out_penalty += 100.0 + (0.015 - x0) * 150.0
        if x1 > 0.985:
            out_penalty += 100.0 + (x1 - 0.985) * 150.0
        if y0 < 0.025:
            out_penalty += 100.0 + (0.025 - y0) * 150.0
        if y1 > 0.965:
            out_penalty += 120.0 + (y1 - 0.965) * 150.0

        box_penalty = 0.0
        for px0, py0, px1, py1 in placed_boxes:
            ox = max(0.0, min(x1, px1) - max(x0, px0) + 0.018)
            oy = max(0.0, min(y1, py1) - max(y0, py0) + 0.018)
            if ox > 0.0 and oy > 0.0:
                box_penalty += ox * oy * 120.0 + 35.0

        margin = 0.018
        dx_dist = np.maximum(
            0.0,
            np.maximum((x0 - margin) - pts_norm[:, 0], pts_norm[:, 0] - (x1 + margin)),
        )
        dy_dist = np.maximum(
            0.0,
            np.maximum((y0 - margin) - pts_norm[:, 1], pts_norm[:, 1] - (y1 + margin)),
        )
        dists = np.hypot(dx_dist, dy_dist)
        inside_count = int(np.sum(dists == 0.0))
        min_dist = float(np.min(dists)) if len(dists) > 0 else 1.0

        arrow_len = float(np.hypot(dx_n, dy_n))
        score = (
            min_dist * 2.5
            - inside_count * 4.0
            - out_penalty
            - box_penalty
            - arrow_len * 3.0
        )
        if score > best_score:
            best_score = score
            best_choice = (dx_n * 330.0, dy_n * 215.0, ha, va)
            best_box = (x0, y0, x1, y1)

    placed_boxes.append(best_box)
    return best_choice


def plot_vertical_vs_horizontal(
    df: pd.DataFrame,
    output_path: Path,
    *,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> Path:
    """Generate Plot 4: Accuracy vs. effective per-feature resolution ``L`` (log scale).

    Compares horizontal encodings (``symbolic``, ``binary``; ``L = n_bins``)
    against vertical positional encodings (``vertical_tuple``, ``vertical_flat``;
    ``L = base ** precision``) with **zero silent averaging** over
    ``discretization``, ``feature_order``, or ``alergia_eps``:
        - Columns stratify by ``(dataset, discretization)``.
        - Rows stratify by learner (``rpni_moore`` and each distinct ``alergia``
          ``eps`` value).
        - ``feature_order`` is explicitly filtered and labeled.
        - Points with ``rejection_rate_mean >= 0.10`` receive compact ``rej XX%``
          callouts.
    """
    work, selected_fo, _ = _prepare_stratified_df(
        df,
        feature_order=feature_order,
        discretization=discretization,
        alergia_eps=alergia_eps,
        filter_feature_order_to_single=True,
    )
    if not work["encoding"].isin(VERTICAL_ENCODINGS).any():
        raise ValueError(
            "No rows with vertical encodings ('vertical_tuple', 'vertical_flat') found."
        )

    included_encodings = {"symbolic", "binary"} | set(VERTICAL_ENCODINGS)
    comp_df = work[work["encoding"].isin(included_encodings)].copy()
    comp_df["effective_resolution"] = compute_effective_resolution(comp_df)
    comp_df = comp_df[
        comp_df["effective_resolution"].notna()
        & np.isfinite(comp_df["effective_resolution"])
        & (comp_df["effective_resolution"] > 0.0)
    ].copy()
    if comp_df.empty or not comp_df["encoding"].isin(VERTICAL_ENCODINGS).any():
        raise ValueError(
            "No valid vertical encoding rows with base and precision found."
        )

    comp_df["series_key"] = comp_df.apply(
        _build_vertical_vs_horizontal_series_key, axis=1
    )

    # Prefer rpni_moore and alergia (including separated alergia__eps=* keys).
    present_keys_lrn = ordered_learners(comp_df["learner_key"].astype(str).tolist())
    row_learners = [
        k
        for k in present_keys_lrn
        if k in VERTICAL_VS_HORIZONTAL_LEARNERS or k.startswith("alergia__eps=")
    ]
    if not row_learners:
        row_learners = present_keys_lrn
    comp_df = comp_df[comp_df["learner_key"].isin(row_learners)].copy()
    style_overrides = _alergia_style_map(row_learners)

    datasets = list(dict.fromkeys(comp_df["dataset"].astype(str)))
    discs = (
        ordered_discretizations(comp_df["discretization"].astype(str).tolist())
        if "discretization" in comp_df.columns
        else []
    )
    col_specs: list[tuple[str, str | None]] = (
        [(ds, d) for ds in datasets for d in discs]
        if discs
        else [(ds, None) for ds in datasets]
    )
    col_specs = [
        (ds, d)
        for ds, d in col_specs
        if not comp_df[
            (comp_df["dataset"] == ds)
            & (True if d is None else comp_df["discretization"] == d)
        ].empty
    ]

    n_rows = len(row_learners)
    n_cols = len(col_specs)

    present_series = set(comp_df["series_key"].astype(str))
    series_order = [k for k in VERTICAL_VS_HORIZONTAL_ORDER if k in present_series]
    series_order.extend(sorted(present_series - set(series_order)))
    has_raw_dt = bool((work["learner"] == "decision_tree_raw").any())

    comp_df = comp_df.sort_values(
        by="effective_resolution", ascending=True, kind="mergesort"
    )

    all_res = comp_df["effective_resolution"].to_numpy(dtype=float)
    present_int_ticks = sorted(
        {
            round(float(r))
            for r in np.unique(all_res)
            if np.isfinite(r) and abs(float(r) - round(float(r))) < 1e-6
        }
    )
    x_ticks = present_int_ticks if present_int_ticks else list(RESOLUTION_TICKS)

    x_lim = (
        min(float(x_ticks[0]), float(np.min(all_res))) * 0.78,
        max(float(x_ticks[-1]), float(np.max(all_res))) * 1.45,
    )
    y_lim = (-0.04, 1.06)

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(max(5.6, 5.0 * n_cols), max(4.2, 4.1 * n_rows)),
            squeeze=False,
        )

        for row_idx, learner_key in enumerate(row_learners):
            learner_label = _resolve_style(learner_key, style_overrides).label
            for col_idx, (dataset, disc_val) in enumerate(col_specs):
                ax: Axes = axes_grid[row_idx, col_idx]
                ax.set_xscale("log")
                _style_grid(ax, axis="both")

                panel = comp_df[
                    (comp_df["dataset"] == dataset)
                    & (comp_df["learner_key"] == learner_key)
                ]
                if disc_val is not None:
                    panel = panel[panel["discretization"] == disc_val]

                dt_raw = work[
                    (work["dataset"] == dataset)
                    & (work["learner"] == "decision_tree_raw")
                ]
                if not dt_raw.empty:
                    raw_acc = float(dt_raw["accuracy_reject_as_wrong_mean"].iloc[0])
                    if np.isfinite(raw_acc):
                        raw_style = get_learner_style("decision_tree_raw")
                        ax.axhline(
                            raw_acc,
                            color=raw_style.color,
                            linestyle="--",
                            linewidth=1.45,
                            alpha=0.82,
                            zorder=2,
                        )

                pending_annotations: list[tuple[float, float, float, str]] = []
                for s_idx, series_key in enumerate(series_order):
                    ssub = panel[panel["series_key"] == series_key].sort_values(
                        by="effective_resolution", ascending=True, kind="mergesort"
                    )
                    if ssub.empty:
                        continue
                    style = _get_vertical_vs_horizontal_style(series_key, s_idx)
                    xs = ssub["effective_resolution"].to_numpy(dtype=float)
                    ys = pd.to_numeric(
                        ssub["accuracy_reject_as_wrong_mean"], errors="coerce"
                    ).to_numpy(dtype=float)
                    rejs = pd.to_numeric(
                        ssub["rejection_rate_mean"], errors="coerce"
                    ).to_numpy(dtype=float)

                    ax.plot(
                        xs,
                        ys,
                        color=style.color,
                        linestyle=style.linestyle,
                        linewidth=2.0,
                        marker=style.marker,
                        markersize=6.4,
                        markerfacecolor=style.color,
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                        zorder=style.zorder,
                    )

                    for x_val, y_val, rej_val in zip(xs, ys, rejs, strict=True):
                        if (
                            np.isfinite(x_val)
                            and np.isfinite(y_val)
                            and np.isfinite(rej_val)
                            and rej_val >= REJECTION_ANNOTATION_THRESHOLD
                        ):
                            pending_annotations.append(
                                (float(x_val), float(y_val), float(rej_val), style.color)
                            )

                ax.set_xlim(*x_lim)
                ax.set_ylim(*y_lim)
                ax.set_xticks(x_ticks)
                ax.set_xticklabels([str(t) for t in x_ticks], fontsize=8.8)
                ax.minorticks_off()
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

                if pending_annotations:
                    data_xy = (
                        panel[["effective_resolution", "accuracy_reject_as_wrong_mean"]]
                        .dropna()
                        .to_numpy(dtype=float)
                    )
                    placed_boxes: list[tuple[float, float, float, float]] = []
                    for x_val, y_val, rej_val, color in sorted(
                        pending_annotations,
                        key=lambda item: (-item[2], item[0]),
                    ):
                        dx, dy, ha, va = _choose_compact_rejection_offset(
                            x_val,
                            y_val,
                            x_lim,
                            y_lim,
                            data_xy,
                            placed_boxes,
                        )
                        ax.annotate(
                            f"rej {rej_val:.0%}",
                            xy=(x_val, y_val),
                            xytext=(dx, dy),
                            textcoords="offset points",
                            ha=ha,
                            va=va,
                            fontsize=7.6,
                            fontweight="bold",
                            color=color,
                            bbox={
                                "boxstyle": "round,pad=0.18",
                                "facecolor": "white",
                                "edgecolor": color,
                                "alpha": 0.90,
                                "linewidth": 0.7,
                            },
                            arrowprops={
                                "arrowstyle": "-",
                                "color": color,
                                "lw": 0.75,
                                "alpha": 0.75,
                                "shrinkA": 1,
                                "shrinkB": 4,
                            },
                            zorder=8,
                        )

                if row_idx == 0:
                    col_title = format_dataset_title(dataset)
                    if disc_val is not None:
                        col_title = (
                            f"{col_title}\n({format_discretization_label(disc_val)})"
                        )
                    ax.set_title(col_title, pad=10)
                if row_idx == n_rows - 1:
                    ax.set_xlabel("Effective Resolution per Feature L (log scale)")
                if col_idx == 0:
                    ax.set_ylabel(f"{learner_label}\nTest Accuracy (Reject = Wrong)")

        legend_handles: list[Line2D] = []
        for s_idx, series_key in enumerate(series_order):
            style = _get_vertical_vs_horizontal_style(series_key, s_idx)
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style.color,
                    linestyle=style.linestyle,
                    linewidth=2.0,
                    marker=style.marker,
                    markersize=6.4,
                    markerfacecolor=style.color,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    label=style.label,
                )
            )
        if has_raw_dt:
            raw_style = get_learner_style("decision_tree_raw")
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=raw_style.color,
                    linestyle="--",
                    linewidth=1.5,
                    label="DT (Raw) Baseline",
                )
            )

        fo_suffix = f" | feature_order={selected_fo}" if selected_fo is not None else ""
        fig.suptitle(
            "Horizontal vs. Vertical Encodings by Effective Resolution L\n"
            f"(Horizontal: L = n_bins | Vertical: L = base^precision{fo_suffix})",
            y=0.985,
        )
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=min(len(legend_handles), 4),
            columnspacing=1.3,
            handlelength=2.2,
            handletextpad=0.5,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
        _save_figure(fig, output_path)
    return output_path


def plot_feature_order_comparison(
    df: pd.DataFrame,
    output_path: Path,
    *,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> Path:
    """Generate Plot 5: Two-row comparison across ``feature_order`` strategies.

    Top row displays mean test accuracy (``accuracy_reject_as_wrong_mean``) and
    bottom row displays mean description length in bits
    (``description_length_mean``, falling back to ``n_states_mean`` only when
    absent). Separates ``(dataset, discretization)`` into columns and distinct
    Alergia ``eps`` values along the learner axis, never silently averaging
    across ``discretization``, ``alergia_eps``, or ``feature_order``.
    """
    if "feature_order" not in df.columns:
        raise ValueError("Summary CSV does not contain 'feature_order' column.")

    work, _, _ = _prepare_stratified_df(
        df,
        feature_order=None,
        discretization=discretization,
        alergia_eps=alergia_eps,
        filter_feature_order_to_single=False,
    )
    seq_df = work[work["learner"].isin(AUTOMATA_LEARNERS)].copy()
    present_fos = [
        fo
        for fo in FEATURE_ORDER_DISPLAY
        if fo in set(seq_df["feature_order"].dropna().astype(str))
    ]
    extra_fos = sorted(
        set(seq_df["feature_order"].dropna().astype(str)) - set(present_fos)
    )
    feature_orders = present_fos + extra_fos
    if len(feature_orders) < 2:
        raise ValueError(
            "plot_feature_order_comparison requires at least 2 distinct feature_order values."
        )

    has_dl = (
        "description_length_mean" in seq_df.columns
        and pd.to_numeric(seq_df["description_length_mean"], errors="coerce")
        .notna()
        .any()
    )
    size_col = "description_length_mean" if has_dl else "n_states_mean"
    size_ylabel = (
        "Mean Description Length\n(bits)"
        if has_dl
        else "Mean Automaton Size\n(Number of States)"
    )

    datasets = list(dict.fromkeys(seq_df["dataset"].astype(str)))
    discs = (
        ordered_discretizations(seq_df["discretization"].astype(str).tolist())
        if "discretization" in seq_df.columns
        else []
    )
    panel_specs: list[tuple[str, str | None]] = (
        [(ds, d) for ds in datasets for d in discs]
        if discs
        else [(ds, None) for ds in datasets]
    )
    panel_specs = [
        (ds, d)
        for ds, d in panel_specs
        if not seq_df[
            (seq_df["dataset"] == ds)
            & (True if d is None else seq_df["discretization"] == d)
        ].empty
    ]
    n_cols = len(panel_specs)
    all_keys = ordered_learners(seq_df["learner_key"].astype(str).tolist())
    style_overrides = _alergia_style_map(all_keys)
    n_fo = len(feature_orders)
    bar_width = 0.72 / max(n_fo, 1)

    with plt.rc_context(PLOT_RC_PARAMS):
        fig, axes_grid = plt.subplots(
            2,
            n_cols,
            figsize=(max(5.2, 4.8 * n_cols), 7.8),
            squeeze=False,
        )

        for col_idx, (dataset, disc_val) in enumerate(panel_specs):
            ax_acc: Axes = axes_grid[0, col_idx]
            ax_size: Axes = axes_grid[1, col_idx]
            _style_grid(ax_acc, axis="y")
            _style_grid(ax_size, axis="y")

            sub = seq_df[seq_df["dataset"] == dataset]
            if disc_val is not None:
                sub = sub[sub["discretization"] == disc_val]

            learners = ordered_learners(sub["learner_key"].astype(str).tolist())
            x_positions = np.arange(len(learners), dtype=float)
            grouped = sub.groupby(["learner_key", "feature_order"], as_index=False).agg(
                acc_mean=("accuracy_reject_as_wrong_mean", "mean"),
                size_mean=(size_col, "mean"),
            )

            acc_vals_all: list[float] = []
            size_vals_all: list[float] = []
            for fo_idx, fo in enumerate(feature_orders):
                label, color = FEATURE_ORDER_STYLES.get(
                    fo, (fo.title(), FALLBACK_COLORS[fo_idx % len(FALLBACK_COLORS)])
                )
                offset = (fo_idx - (n_fo - 1) / 2.0) * bar_width
                acc_heights: list[float] = []
                size_heights: list[float] = []
                for lrn in learners:
                    match = grouped[
                        (grouped["learner_key"] == lrn)
                        & (grouped["feature_order"] == fo)
                    ]
                    acc_heights.append(
                        float(match["acc_mean"].iloc[0]) if not match.empty else np.nan
                    )
                    size_heights.append(
                        float(match["size_mean"].iloc[0]) if not match.empty else np.nan
                    )
                acc_vals_all.extend(v for v in acc_heights if np.isfinite(v))
                size_vals_all.extend(v for v in size_heights if np.isfinite(v))

                ax_acc.bar(
                    x_positions + offset,
                    acc_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    label=label if col_idx == 0 else None,
                    zorder=3,
                )
                ax_size.bar(
                    x_positions + offset,
                    size_heights,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )

            learner_labels = [
                _resolve_style(lrn, style_overrides).label for lrn in learners
            ]
            for ax in (ax_acc, ax_size):
                ax.set_xticks(x_positions)
                ax.set_xticklabels(
                    learner_labels,
                    rotation=15 if len(learners) >= 4 else 0,
                    ha="right" if len(learners) >= 4 else "center",
                )

            if acc_vals_all:
                lower = max(0.0, np.floor((min(acc_vals_all) - 0.06) * 20.0) / 20.0)
                upper = min(1.04, max(acc_vals_all) + 0.06)
                ax_acc.set_ylim(lower, upper)
            ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

            if size_vals_all:
                ax_size.set_ylim(0.0, max(size_vals_all) * 1.15)
            ax_size.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{round(v):,}" if v >= 0 else "")
            )

            panel_title = format_dataset_title(dataset)
            if disc_val is not None:
                panel_title = f"{panel_title}\n({format_discretization_label(disc_val)})"
            ax_acc.set_title(panel_title)
            ax_size.set_xlabel("Learner")
            if col_idx == 0:
                ax_acc.set_ylabel("Mean Test Accuracy\n(Reject = Wrong)")
                ax_size.set_ylabel(size_ylabel)

        handles, labels = axes_grid[0, 0].get_legend_handles_labels()
        fig.suptitle(
            "Effect of Feature Ordering Across Automata Learners (Mean over Encodings & L)",
            y=0.985,
        )
        fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(handles),
            columnspacing=1.8,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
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
    *,
    feature_order: str | None = None,
    discretization: str | None = None,
    alergia_eps: str | float | None = None,
) -> dict[str, Path]:
    """Load summary CSV and generate diagnostic PNG plots."""
    df = load_summary_csv(input_path)
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = derive_output_prefix(df, input_path)

    outputs: dict[str, Path] = {
        "pareto": plot_pareto_complexity_accuracy(
            df,
            outdir / f"{prefix}_pareto_complexity_accuracy.png",
            feature_order=feature_order,
            discretization=discretization,
            alergia_eps=alergia_eps,
        ),
        "encoding": plot_encoding_comparison(
            df,
            outdir / f"{prefix}_encoding_comparison.png",
            feature_order=feature_order,
            discretization=discretization,
            alergia_eps=alergia_eps,
        ),
        "n_bins": plot_n_bins_effect(
            df,
            outdir / f"{prefix}_n_bins_effect.png",
            feature_order=feature_order,
            discretization=discretization,
            alergia_eps=alergia_eps,
        ),
    }

    if bool(df["encoding"].isin(VERTICAL_ENCODINGS).any()):
        outputs["vertical_vs_horizontal"] = plot_vertical_vs_horizontal(
            df,
            outdir / f"{prefix}_vertical_vs_horizontal.png",
            feature_order=feature_order,
            discretization=discretization,
            alergia_eps=alergia_eps,
        )
    else:
        logger.info(
            "Skipping vertical_vs_horizontal plot: no vertical encoding rows in %s",
            input_path,
        )

    if (
        feature_order is None
        and "feature_order" in df.columns
        and df.loc[df["learner"].isin(AUTOMATA_LEARNERS), "feature_order"]
        .dropna()
        .nunique()
        >= 2
    ):
        outputs["feature_order"] = plot_feature_order_comparison(
            df,
            outdir / f"{prefix}_feature_order_comparison.png",
            discretization=discretization,
            alergia_eps=alergia_eps,
        )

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
        "--feature-order",
        type=str,
        default=None,
        help="Optional explicit feature_order filter (default: 'original' when multiple exist).",
    )
    parser.add_argument(
        "--discretization",
        type=str,
        default=None,
        help="Optional explicit discretization filter (default: separate panels per strategy).",
    )
    parser.add_argument(
        "--alergia-eps",
        type=str,
        default=None,
        help="Optional explicit Alergia eps filter (default: separate curves/rows per eps).",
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

    generate_all_plots(
        input_path=args.input,
        outdir=args.outdir,
        feature_order=args.feature_order,
        discretization=args.discretization,
        alergia_eps=args.alergia_eps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
