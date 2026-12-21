# AGENTS.md — Automata Learning on Tabular Data

## 1. Project Overview
This repository implements an experimental pipeline to evaluate passive automata learning algorithms (DFA, Moore/Mealy machines, Stochastic Automata / Markov Chains) on tabular numerical datasets converted into string representations.
- **Core Stack:** Python 3.11+, managed exclusively via `uv`.
- **Libraries:** `aalpy`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `ucimlrepo`.
- **Dev Tools:** `pytest` (testing), `ruff` (linting/formatting).

## 2. Repository Structure
- `src/datasets.py`: Data loading and stratified train/val/test splitting.
- `src/encoders.py`: Discretization and string encoding (Binary, Gray Code, Symbolic).
- `src/learners.py`: Unified wrappers for AALpy algorithms (RPNI, Moore, Alergia) and baselines (`DecisionTreeClassifier`).
- `src/metrics.py`: Structural metrics (states, transitions, depth, density) and performance metrics (Accuracy, F1, rejection rate, training time).
- `src/run_experiment.py`: Controlled experiment runner that logs results to `results/`.
- `tests/`: Unit tests for all critical components.
- `results/`: Output CSV/JSON logs and plots (never overwrite past runs silently).

## 3. Non-Negotiable Scientific & ML Rules
1. **ZERO Data Leakage:** Discretizers, scalers, and encoders MUST be `.fit()` ONLY on `X_train` and then `.transform()` on `X_val` and `X_test`. Fitting on the full dataset is strictly forbidden.
2. **Reproducibility:** Every stochastic operation (splits, K-Means, learners) MUST accept and use an explicit `random_seed` (default `42`).
3. **Explicit Handling of Unrecognized Strings:** Passive automata (e.g., incomplete DFAs/Moore machines) may fail to process unseen test strings. NEVER silently drop them or crash. Track and report `rejection_rate` explicitly, and define a clear fallback policy (e.g., count as incorrect or majority class) documented in `metrics.py`.
4. **Controlled Experiments:** Log every run with its full configuration (dataset, seed, n_bins, discretization method, encoding, learner, hyperparameters) + timestamp + git commit hash into a structured CSV/JSON file in `results/`.

## 4. Coding & Workflow Standards
- **Language:** All code, docstrings, comments, and documentation files (including `DESIGN.md` and `README.md`) MUST be written in English.
- **Commands:** Always run Python and tools via `uv run` (e.g., `uv run pytest`, `uv run ruff check .`, `uv run python src/run_experiment.py`). Never use bare `pip` or global `python`.
- **Type Hints & Interfaces:** Use Python type hints everywhere. Keep modules decoupled using clean base classes or Protocols (`BaseEncoder`, `BaseLearner`).
- **Testing Mandate:** Any new encoder, discretization strategy, or metric calculation MUST include unit tests in `tests/` verifying edge cases and known mathematical outputs (e.g., verifying that adjacent bins in `GrayCodeEncoder` differ by exactly 1 bit).
- **Before Finishing Any Task:**
  1. Run `uv run ruff check --fix .`
  2. Run `uv run pytest` and ensure 100% pass.
  3. Do not leave dead code, hardcoded local paths, or unlogged print-only experiments.
