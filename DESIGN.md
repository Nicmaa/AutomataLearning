# DESIGN.md — Architecture of the Automata Learning Pipeline

This document formalizes the architectural, mathematical, and experimental design decisions governing `src/datasets.py`, `src/encoders.py`, `src/learners.py`, `src/metrics.py`, `src/run_experiment.py`, and `src/plot_results.py`.

Every decision adheres to the non-negotiable scientific and engineering rules in `AGENTS.md`: **zero data leakage**, **deterministic reproducibility via `random_seed`**, **explicit handling of rejected strings**, **full experiment traceability**, and **unit test coverage**.

---

## 1. Architecture and Module Interfaces

### 1.1 Decoupling Principle
Modules maintain strict separation of concerns:
- `src/datasets.py`: UCI dataset loading and stratified split generation (single split and K-Fold), performing no preprocessing.
- `src/encoders.py`: Discretization and string/sequence encoding, providing horizontal bin-based encoders (`BaseEncoder`: `BinaryEncoder`, `GrayCodeEncoder`, `SymbolicEncoder`) and the vertical positional digit encoder (`VerticalPositionalEncoder`).
- `src/learners.py`: Unified wrappers for passive `aalpy` algorithms (`RPNI-DFA`, `RPNI-Moore`, `Alergia`) and `DecisionTreeClassifier` baselines, **decoupled from the encoder**.
- `src/metrics.py`: Pure, unit-testable computation of performance metrics (train and test, including rejection fallback policies) and structural metrics.
- `src/run_experiment.py`: Controlled experiment runner that strictly enforces `encoder.fit(X_train)` inside each split/fold, routes each learner's declared input representation, collects metrics and timings, and writes logs to `results/`.
- `src/plot_results.py`: Post-hoc plotting CLI that consumes `*_summary.csv` logs and exports 300-DPI diagnostic figures (including the horizontal vs. vertical effective-resolution comparison).

**Rationale:** Keeping the encoder outside `BaseLearner` avoids redundantly refitting `KBinsDiscretizer` for each learner on the same fold, allows every learner to be unit-tested in isolation on synthetic sequences or matrices, and guarantees that all automata learners and `decision_tree_discretized` observe the exact same discretization bins on each fold.

### 1.2 Extension to `src/datasets.py`
Alongside the existing `stratified_split(...)`, we add:
```python
def stratified_kfold_splits(
    dataset: TabularDataset,
    n_splits: int = 5,
    random_seed: int = 42,
) -> list[DatasetSplit]:
    ...
```
This uses `sklearn.model_selection.StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)` and returns a list of `DatasetSplit` instances (`X_val=None`, `y_val=None`) containing `float64`/`int64` arrays.

### 1.3 Contracts in `src/learners.py`
Shared data structures between `learners.py` and `metrics.py`:

```python
InputRepresentation = Literal["sequences", "discretized", "raw"]

@dataclass(frozen=True)
class PredictionResult:
    """Uniform output of BaseLearner.predict()."""
    y_pred: np.ndarray        # shape (n_samples,), dtype int64; value -1 where rejected_mask is True
    rejected_mask: np.ndarray # shape (n_samples,), dtype bool; True if the string/sequence is rejected

@dataclass(frozen=True)
class StructuralMetrics:
    """Uniform structural metrics for automata and tree baselines."""
    n_states: int
    n_transitions: int
    max_depth: int
    transition_density: float | None  # None for DecisionTree
    is_input_complete: bool | None    # bool for automata; True for DecisionTree
    description_length: float | None = None  # bit-level MDL; None for decision_tree_raw
```

Abstract base class `BaseLearner(ABC)`:
- `name: str` — canonical learner identifier used in logs (e.g., `"rpni_dfa"`, `"rpni_moore"`, `"alergia"`, `"decision_tree_discretized"`, `"decision_tree_raw"`).
- `input_representation: InputRepresentation` — declarative property telling the runner what representation to pass to `fit`/`predict`:
  - `"sequences"`: `list[tuple[str, ...]]` produced by `encoder.transform_sequences(X)` (used by `RPNIDFALearner`, `RPNIMooreLearner`, `AlergiaLearner`).
  - `"discretized"`: integer `np.ndarray` produced by `encoder.discretize(X)` (used by `DecisionTreeLearner` in discretized mode).
  - `"raw"`: original continuous `np.ndarray` `X` (used by `DecisionTreeLearner` in raw mode).
- `supports_multiclass: bool` — `False` for `RPNIDFALearner`, `True` for all other learners.
- `alphabet_size: int | None` — theoretical encoder alphabet size $|\Sigma|$, passed to sequence learners for normalized `transition_density` and `description_length` computation.
- `is_fitted: bool` — fitted state (calling `predict` or `get_structural_metrics` before `fit` raises `NotFittedError`).
- `fit(X, y) -> Self` — trains the model exclusively on training data.
- `predict(X) -> PredictionResult` — returns predictions and an explicit rejection mask without crashing on unseen sequences.
- `get_structural_metrics() -> StructuralMetrics` — returns the structural metrics of the fitted model.
- `get_hyperparams() -> dict[str, Any]` — JSON-serializable dictionary of the learner's effective hyperparameters (excluding `random_seed` so multi-seed Repeated K-Fold runs share identical `hyperparams_json` keys).

Factory `create_learner(name: str, ...) -> BaseLearner` instantiates learners from configuration.

### 1.4 Clean Factorial Discretization, `VerticalPositionalEncoder`, and `compute_feature_order` (`src/encoders.py`)
Both horizontal encoders (`BaseEncoder`: `BinaryEncoder`, `GrayCodeEncoder`, `SymbolicEncoder`) and `VerticalPositionalEncoder` share the exact same `KBinsDiscretizer(encode="ordinal", strategy=..., random_state=random_seed)` backend fitted strictly on `X_train`:

- **Horizontal `BaseEncoder`**:
  - Supports `strategy` $\in \{\text{"uniform"}, \text{"quantile"}, \text{"kmeans"}\}$ (`exp002` factorial default: `{"uniform", "quantile"}`).
- **`VerticalPositionalEncoder(base, precision, mode="tuple", discretization="uniform", random_seed=42)`**:
  - **Parameters & validation**:
    - `base: int` ($\ge 2$): positional radix $b$.
    - `precision: int` ($\ge 1$): number of positional digits extracted per feature, defining effective bin count $L = b^{\text{precision}}$.
    - `mode: Literal["tuple", "flat"] = "tuple"`: output sequence layout.
    - `discretization: Literal["uniform", "quantile"] = "uniform"`: discretization strategy passed to `KBinsDiscretizer(n_bins=L, encode="ordinal", strategy=discretization, random_state=random_seed)`.
  - **Bin-matrix parity (clean factorial guarantee)**:
    - At equal $(L, \text{strategy}, \text{fold})$ with $L = \text{n\_bins} = b^{\text{precision}}$, `VerticalPositionalEncoder.discretize(X)` and `BaseEncoder.discretize(X)` produce the **exact same** integer bin-index matrix `int64` in $[0, L - 1]$, completely decoupling discretization geometry (`uniform` vs. `quantile`) from serialization layout (horizontal vs. vertical).
    - Constant features and unseen test outliers inherit `KBinsDiscretizer`'s leakage-free behavior (constant features collapse to bin `0` -> all `"0"` digits; out-of-range test values clip to `0` or `n_bins_[j] - 1`).
  - **Exact positional digit decomposition**:
    - Each integer bin index $k_{i,j} \in [0, L - 1]$ is decomposed into `precision` base-$b$ digits from most significant to least significant via exact integer division (`//` and `%`), with zero floating-point drift.
  - **Output modes & theoretical alphabet size $|\Sigma|$** (for $d$ input features):
    - `mode="tuple"` (`encoding="vertical_tuple"`): sequences of length `precision` where each token joins all $d$ feature digits at significance level $p$ with `"_"` (e.g., `("1_0", "1_1", "0_0")`). Theoretical alphabet size is $|\Sigma| = b^d$.
    - `mode="flat"` (`encoding="vertical_flat"`): sequences of length $\text{precision} \cdot d$ interleaved across features by significance level (e.g., `("1", "0", "1", "1", "0", "0")`). Theoretical alphabet size is $|\Sigma| = b$.
- **Leakage-free feature ordering (`compute_feature_order`)**:
  - Pure function `compute_feature_order(X_train, y_train, strategy: Literal["original", "mutual_info", "random"], random_seed: int) -> np.ndarray`:
    - `"original"`: identity permutation `[0, 1, ..., d - 1]`.
    - `"mutual_info"`: descending `sklearn.feature_selection.mutual_info_classif(X_train, y_train, random_state=random_seed)` score with deterministic tie-breaking by ascending feature index.
    - `"random"`: deterministic random permutation via `np.random.default_rng(random_seed).permutation(d)`.
  - Always computed strictly inside each training fold on `(split.X_train, split.y_train)` before fitting encoders, and applied identically to `X_train` and `X_eval`.

---

## 2. AALpy Learners, Collisions, and Multiclass Handling

### 2.1 Training Discretization Collisions (RPNI-DFA and RPNI-Moore)
In `aalpy` 2.0.1, `run_RPNI` returns `None` if the training data contains the same input sequence with different labels (non-determinism). Under tabular discretization (especially with low `n_bins`), two distinct rows in `X_train` can map to the exact same encoded string while belonging to different classes.

**Decision:**
- Before invoking `run_RPNI`, the training set is deduplicated by grouping on each unique sequence `seq: tuple[str, ...]`.
- If `seq` has conflicting labels, its assigned label is selected via **majority vote** among the `X_train` samples producing `seq`.
- **Deterministic tie-breaking** (when vote counts are tied):
  1. class with the highest global frequency in `y_train`;
  2. if still tied, the smallest integer `class_id`.
- `train_conflict_rate` is decoupled from learners and computed via the pure function `compute_conflict_rate(encoded_X, y)` in `src/metrics.py`:
  $$\text{train\_conflict\_rate} = \frac{\text{number of samples in } X_{\text{train}} \text{ whose discrete encoding has } \ge 2 \text{ distinct labels}}{|X_{\text{train}}|}$$
  The runner invokes `compute_conflict_rate` on the encoded `X_train` for **all** discretized learners (`rpni_dfa`, `rpni_moore`, `alergia`, and `decision_tree_discretized`) and logs `0.0` only for `decision_tree_raw`.

**Rationale:** Ensures `run_RPNI` always receives deterministic training data and never returns `None` due to discretization collisions, while measuring representation separability loss uniformly across every discretized learner rather than only RPNI.

### 2.2 `RPNIDFALearner` (Binary) and `RPNIMooreLearner` (Binary & Multiclass)
- **`RPNIDFALearner`**:
  - Wraps `run_RPNI(data, automaton_type="dfa", algorithm=..., input_completeness=..., print_info=False)`.
  - Requires exactly 2 classes (`n_classes == 2`), deterministically mapping the two sorted classes observed in `fit` to `{False, True}`.
  - On multiclass datasets (`n_classes > 2`, e.g., Iris): `supports_multiclass = False`; calling `fit` with >2 classes raises `ValueError`, while `run_experiment.py` performs a controlled, logged skip.
  - **Rationale:** A DFA is inherently a binary language recognizer (accept/reject); forcing a One-vs-Rest ensemble would distort both the automaton semantics and structural complexity comparisons (sum of $K$ DFAs vs. a single Moore machine).
- **`RPNIMooreLearner`**:
  - Wraps `run_RPNI(data, automaton_type="moore", algorithm=..., input_completeness=..., print_info=False)` using integer class labels.
  - Natively supports both binary and multiclass classification.
- **Test-time sequence execution (both)**:
  - Default `input_completeness=None` (configurable hyperparameter supporting `"sink_state"` and `"self_loop"` as well).
  - Sequences are stepped symbol by symbol starting from `initial_state`: if a symbol `sym` has no defined transition in `state.transitions` (incomplete automaton), no exception is raised and the sequence is marked as **rejected** (`rejected_mask[i] = True`, `y_pred[i] = -1`).

### 2.3 Binary and Multiclass Classification with `AlergiaLearner`
In `aalpy` 2.0.1, `run_Alergia(..., automaton_type="mc", eps=...)` learns a generative Markov Chain from traces that must all share the same initial symbol.

**Decision (One-MC-per-class Generative Classifier):**
- During `fit(sequences, y)`:
  - For each class $c \in \mathcal{C}$ present in `y_train`, class sequences are prepended with a shared sentinel start token `"__START__"` (i.e., `["__START__", s_1, s_2, ..., s_L]`).
  - An independent Markov Chain $M_c = \text{run\_Alergia}(\text{data}_c, \text{automaton\_type}=\text{"mc"}, \text{eps}=\text{eps})$ is learned per class.
  - Class log-priors $\log P(c) = \log(N_c / N_{\text{train}})$ are computed and stored.
- During `predict(sequences)`:
  - For each class $c$, the exact log-likelihood $\log P(x \mid M_c)$ is computed deterministically by traversing $M_c$ from its initial state (`output == "__START__"`): at each step $t$, probability mass is propagated across outgoing transitions `(next_state, prob)` matching `next_state.output == x[t]` (summing probabilities via a forward pass in the general case where multiple states share an output symbol) and accumulated in log space. If no transition with probability $> 0$ exists for `x[t]`, then $P(x \mid M_c) = 0$ ($\log P = -\infty$).
  - The class score is:
    - when `use_class_priors=True` (default, MAP): $\text{score}(c \mid x) = \log P(x \mid M_c) + \log P(c)$;
    - when `use_class_priors=False` (MLE): $\text{score}(c \mid x) = \log P(x \mid M_c)$.
  - If $P(x \mid M_c) = 0$ for **all** classes $c \in \mathcal{C}$, the sequence is marked as **rejected** (`rejected_mask[i] = True`, `y_pred[i] = -1`).
  - Otherwise, the predicted class is $\arg\max_c \text{score}(c \mid x)$ (with deterministic tie-breaking by highest class prior, then smallest `class_id`).

**Rationale:** Handles binary and multiclass classification uniformly, avoids arbitrary smoothing heuristics that would mask lack of stochastic model coverage, and preserves full semantic consistency with `rejection_rate`.

---

## 3. Rejected String Handling and Metrics (`src/metrics.py`)

### 3.1 Parallel Fallback Policies on the Test Set
Rejected strings are never silently dropped. Given `PredictionResult(y_pred, rejected_mask)`, `y_true`, `classes`, and `majority_class` (computed **exclusively on `y_train`**, with deterministic tie-breaking to the smallest `class_id`), `metrics.py` computes **both policies in parallel**:

1. **`majority_fallback`**:
   - Construct `y_pred_maj` by replacing every entry where `rejected_mask == True` with `majority_class`.
   - Compute `accuracy_majority_fallback` and `f1_macro_majority_fallback`.
2. **`reject_as_wrong`**:
   - Every rejected sample always counts as an incorrect prediction:
     - `accuracy_reject_as_wrong`: $\frac{1}{N} \sum_{i=1}^N \mathbb{I}[\neg \text{rejected}_i \land \hat{y}_i = y_i]$.
     - `f1_macro_reject_as_wrong`: computed by passing `y_pred` with sentinel `-1` (outside `classes`) to `f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)`. Each rejected sample of true class $c$ is thus counted as a **False Negative** for class $c$ (lowering its recall) without injecting arbitrary False Positives into any other class.
3. **Coverage and selective metrics (accepted strings only)**:
   - `rejection_rate = n_rejected / n_samples` (`0.0` if `n_samples == 0`).
   - `accepted_accuracy` and `accepted_f1_macro`: computed exclusively on the subset `~rejected_mask`. If `n_accepted == 0` (`rejection_rate == 1.0`), both return `float("nan")` (avoiding division by zero or misleading `0.0` scores).

### 3.2 Training Set Metrics (Overfitting Measurement)
To directly measure the generalization gap between training and test performance, the runner also evaluates the fitted learner on `X_train` and explicitly logs:
- `train_rejection_rate`
- `train_accuracy` (using the `majority_fallback` policy, which coincides with `reject_as_wrong` whenever `train_rejection_rate == 0`)
- `train_f1_macro` (using the `majority_fallback` policy, `average="macro"`, `labels=classes`, `zero_division=0`)

### 3.3 Structural Metric Definitions
To compare model complexity and compactness across DFA, Moore, Alergia, and DecisionTree with unambiguous mathematical definitions:

- **`n_states`** ($|S|$):
  - DFA / Moore / single MC: number of states in the automaton (`len(automaton.states)`).
  - Alergia (across $K$ classes): $\sum_{c=1}^{K} |S_c|$.
  - DecisionTree: `clf.tree_.node_count` (internal nodes + leaves).
- **`n_transitions`** ($|T|$):
  - DFA / Moore: total number of defined transitions $\sum_{s \in S} |\text{transitions}(s)|$.
  - Single MC (Alergia): total number of transitions with probability $> 0$, $\sum_{s \in S_c} |\{(s', p) \in \text{transitions}(s) : p > 0\}|$.
  - Alergia (across $K$ classes): $\sum_{c=1}^{K} |T_c|$.
  - DecisionTree: `node_count - 1` (number of edges in the tree).
- **`max_depth`**:
  - Automata (DFA, Moore, single MC): **maximum shortest-path BFS distance** from the initial state across all reachable states:
    $$\text{max\_depth} = \max_{s \in \text{Reachable}(s_0)} d_{\text{BFS}}(s_0, s)$$
    (`0` for a single-state automaton). This metric is exact in $O(|S| + |T|)$, well-defined in the presence of cycles, and coincides identically with `clf.get_depth()` on trees.
  - Alergia (across $K$ classes): $\max_{c=1,\dots,K} \text{max\_depth}(M_c)$.
  - DecisionTree: `int(clf.get_depth())`.
- **`transition_density`**:
  - Let $|\Sigma| = \text{encoder.alphabet\_size}$ be the **theoretical alphabet size of the encoder** (`2` for `BinaryEncoder` and `GrayCodeEncoder`, `n_bins` for `SymbolicEncoder`, $b^d$ for `VerticalPositionalEncoder(..., mode="tuple")`, and $b$ for `VerticalPositionalEncoder(..., mode="flat")`). Using the theoretical $|\Sigma|$ (rather than only symbols observed in the training fold) keeps the denominator invariant and directly comparable across folds and discretization strategies.
  - DFA / Moore:
    $$\text{transition\_density} = \frac{|T|}{|S| \cdot |\Sigma|} \in [0, 1]$$
    (`0.0` if $|S| = 0$ or $|\Sigma| = 0$; equals `1.0` for an input-complete automaton over the full encoder alphabet).
  - Alergia (across $K$ classes): mean across the $K$ Markov Chains:
    $$\text{transition\_density} = \frac{1}{K} \sum_{c=1}^{K} \frac{|T_c|}{|S_c| \cdot |\Sigma|}$$
  - DecisionTree: `None` (serialized as empty/`NaN` in CSV), since binary numerical splits do not operate over a comparable finite symbolic alphabet $\Sigma$.
- **`is_input_complete`**:
  - DFA / Moore: `True` if every state has a defined transition for all $|\Sigma|$ symbols of the theoretical alphabet, `False` otherwise.
  - Alergia: `True` if every class MC is input-complete over all $|\Sigma|$ symbols, `False` otherwise.
  - DecisionTree: `True` (every numerical input vector produces a prediction, `rejection_rate == 0.0`).
- **`description_length`** (in bits):
  - To compare model complexity across heterogeneous model families (deterministic automata, stochastic Markov Chains, and discretized Decision Trees) on a common information-theoretic bit scale, every $\log_2(\cdot)$ uses $\log_2(\max(\text{arg}, 1))$ to stay non-negative and domain-safe:
  - **DFA / Moore** (with $K$ classes):
    $$\text{DL}_{\text{det}} = |T| \cdot \bigl(\log_2\max(|S|, 1) + \log_2\max(|\Sigma|, 1)\bigr) + |S| \cdot \log_2\max(K, 1)$$
  - **Alergia (One-MC-per-class)** (for each class $c$ with $N_c$ training samples, summed across classes):
    $$\text{DL}_{\text{Alergia}} = \sum_{c=1}^{K} \Bigl[ |S_c| \cdot \log_2\max(|\Sigma|, 1) + |T_c| \cdot \bigl(\log_2\max(|S_c|, 1) + 0.5 \cdot \log_2\max(N_c, 1)\bigr) \Bigr]$$
  - **`decision_tree_discretized`** (with $d$ features, $L = \text{n\_bins}$, $K$ classes, $\text{n\_nodes} = \text{n\_internal} + \text{n\_leaves}$):
    $$\text{DL}_{\text{DT-disc}} = \text{n\_nodes} + \text{n\_internal} \cdot \bigl(\log_2\max(d, 1) + \log_2\max(L - 1, 1)\bigr) + \text{n\_leaves} \cdot \log_2\max(K, 1)$$
  - **`decision_tree_raw`**: `None` (serialized as empty/`NaN` in CSV), because continuous real-valued split thresholds have no fixed discrete bit-width comparable to binned models.

---

## 4. Fair Comparison with `DecisionTreeClassifier`

To decouple the effect of **discretization** from the effect of the **learning algorithm**, we include two explicit baselines powered by `sklearn.tree.DecisionTreeClassifier(random_state=random_seed, ...)`:

1. **`decision_tree_discretized`** (`input_representation = "discretized"`):
   - Trained and evaluated on the integer bin-index matrix `encoder.discretize(X)` produced by the same discretizer fitted on `X_train`.
   - **Deduplication across `encoding`**: since `encoder.discretize(X)` depends only on `(n_bins, discretization, random_seed)` and not on `binary`/`gray`/`symbolic`, the runner executes `decision_tree_discretized` **once per `(dataset, random_seed, fold_idx, n_bins, discretization, dt_hyperparams)`**, logging `encoding="discretized"`.
2. **`decision_tree_raw`** (`input_representation = "raw"`):
   - Trained and evaluated on the original continuous features `X_train`/`X_test` as an upper-bound reference without discretization loss.
   - **Deduplication across discretization and encoding**: the runner executes it **once per `(dataset, random_seed, fold_idx, dt_hyperparams)`**, logging `n_bins=None`, `discretization="none"`, `encoding="raw"`.

---

## 5. Validation Strategy (`src/run_experiment.py`)

The runner supports two configurable validation modes:
- **`validation_mode = "kfold"` (default for comparative benchmarks)**:
  - Uses `stratified_kfold_splits(dataset, n_splits=5, random_seed=random_seed)` (`n_splits` configurable).
  - Substantially reduces evaluation variance on small datasets such as Iris (150 samples -> only 30 test samples under an 80/20 split).
  - **Zero data leakage**: `encoder.fit(fold.X_train)` is executed fresh inside every fold.
- **`validation_mode = "single_split"` (for fast debugging or validation-set tuning)**:
  - Uses `stratified_split(dataset, test_size=..., val_size=..., random_seed=...)` from `src/datasets.py` (`fold_idx = 0`).
  - When `val_size > 0`, supports evaluating on `X_val` (or on `X_test` for final reporting), while always fitting encoders strictly on `split.X_train`.

All empirical parameters (`datasets`, `seeds`, `n_bins_list`, `discretization_strategies`, `encodings`, `vertical_base_precisions`, `feature_orders`, `learners`, multi-value `alergia_eps`, RPNI/Alergia/DecisionTree hyperparameters, `validation_mode`, `n_splits`, `test_size`, `val_size`) are exposed as structured configuration (dataclass + CLI flags).

### 5.1 Default Clean Factorial Grid (`exp002`) & Multi-Seed Repeated K-Fold
On every stratified fold (across one or more seeds supplied via `--seeds`), `src/run_experiment.py` evaluates three strictly leakage-free blocks on identical train/test splits:
1. **Raw baseline**: `decision_tree_raw` (once per dataset, seed, fold, strictly with `feature_order="original"`, `train_conflict_rate=0.0`, `description_length=None`).
2. **Sequence learners (`{uniform, quantile} × {horizontal, vertical}` across `--feature-orders` and `--alergia-eps`)**:
   - Inside each fold, `compute_feature_order(split.X_train, split.y_train, strategy=feature_order, random_seed=seed)` computes the feature permutation strictly on training data (logged per-fold as `feature_order` and comma-separated `feature_permutation`, e.g., `"0,1,2,3"`).
   - **Horizontal grid**: `n_bins` $\in \{2, 4, 8, 16\}$, `discretization` $\in \{\text{"uniform"}, \text{"quantile"}\}$ (`"kmeans"` remains available via `--discretization`), `encoding` $\in \{\text{"binary"}, \text{"gray"}, \text{"symbolic"}\}$.
   - **Vertical positional grid**: `DEFAULT_VERTICAL_BASE_PRECISIONS = ((2, 1), (2, 2), (2, 3), (2, 4))` ($L \in \{2, 4, 8, 16\}$ matching horizontal `n_bins` exactly; base 10 remains configurable via `--vertical-configs`), `discretization` $\in \{\text{"uniform"}, \text{"quantile"}\}$, `encoding` $\in \{\text{"vertical\_tuple"}, \text{"vertical\_flat"}\}$.
   - `alergia` sweeps all configured `--alergia-eps` values (default `(0.05,)`).
   - `compute_conflict_rate(X_train_seq, split.y_train)` is computed for every encoded sequence representation and logged identically for RPNI and Alergia.
3. **Discretized tree baseline**: `decision_tree_discretized` runs deduplicated once per `(dataset, seed, fold, n_bins, discretization)` strictly with `feature_order="original"`, `train_conflict_rate = compute_conflict_rate(X_train_disc, split.y_train)`, and `description_length` computed with $L = \text{n\_bins}$.

---

## 6. Results Schema and Persistence Policy in `results/`

### 6.1 Non-Overwriting Policy
Each runner execution creates two fresh files with a timestamp and optional tag, ensuring past runs are never overwritten (if a filename collision occurs within the same second, a progressive suffix `_01`, `_02`, ... is appended):
1. `results/exp_<YYYYMMDD_HHMMSS>_<tag>.csv` — granular log (**one row per fold**).
2. `results/exp_<YYYYMMDD_HHMMSS>_<tag>_summary.csv` — aggregated summary table (`mean` and `std` across folds for each unique configuration).

### 6.2 Per-Fold CSV Schema (`exp_<timestamp>_<tag>.csv`)

| Group | Columns |
| :--- | :--- |
| **Run Metadata** | `run_id`, `timestamp`, `git_commit` |
| **Configuration** | `dataset`, `validation_mode`, `n_splits`, `fold_idx`, `random_seed`, `n_bins`, `discretization`, `encoding`, `base`, `precision`, `feature_order`, `feature_permutation`, `alphabet_size`, `learner`, `hyperparams_json` |
| **Train Performance** | `n_train_samples`, `train_conflict_rate`, `train_accuracy`, `train_f1_macro`, `train_rejection_rate` |
| **Test Performance** | `n_test_samples`, `n_accepted`, `n_rejected`, `rejection_rate`, `accuracy_majority_fallback`, `f1_macro_majority_fallback`, `accuracy_reject_as_wrong`, `f1_macro_reject_as_wrong`, `accepted_accuracy`, `accepted_f1_macro` |
| **Structural Metrics** | `n_states`, `n_transitions`, `max_depth`, `transition_density`, `description_length`, `is_input_complete` |
| **Timings** | `train_time_s`, `predict_time_s` |

Schema notes:
- `git_commit`: short commit hash obtained via `git rev-parse --short HEAD` (falling back to `"unknown"` outside a git repo, with a `"-dirty"` suffix if uncommitted changes exist).
- `discretization`: logged as `"uniform"` or `"quantile"` (or `"kmeans"` for horizontal) for **both** horizontal and vertical encoders (`"none"` for `decision_tree_raw`); horizontal vs. vertical families are distinguished by `encoding`.
- `base`, `precision`: nullable `Int64` columns populated for vertical positional runs (`encoding` $\in \{\text{"vertical\_tuple"}, \text{"vertical\_flat"}\}$ with `n_bins=NaN`) and left as `NaN` (empty in CSV) for horizontal encoders (`binary`, `gray`, `symbolic`) and Decision Tree baselines (`decision_tree_discretized`, `decision_tree_raw`).
- `feature_order`, `feature_permutation`: `feature_order` records the ordering strategy (`"original"`, `"mutual_info"`, `"random"`); `feature_permutation` records the exact per-fold column permutation (e.g., `"2,0,3,1"`).
- `hyperparams_json`: key-sorted JSON string (`json.dumps(..., sort_keys=True)`) holding learner-specific hyperparameters **excluding `random_seed`** (e.g., `{"algorithm": "gsm", "input_completeness": null}` for RPNI, `{"eps": 0.05, "use_class_priors": true}` for Alergia, `{"criterion": "gini", "max_depth": null, "min_samples_leaf": 1, "min_samples_split": 2}` for DecisionTree).
- **Repeated K-Fold Summary (`*_summary.csv`)**: rows are grouped (with `dropna=False`) by `(dataset, validation_mode, n_splits, n_bins, discretization, encoding, base, precision, feature_order, alphabet_size, learner, hyperparams_json)` — explicitly **excluding `random_seed`** and `feature_permutation` — so multi-seed Repeated K-Fold runs collapse into **exactly one summary row per configuration**, reporting `n_runs` ($\text{seeds} \times \text{folds}$), `n_seeds`, `mean` and `std` across all runs for all numeric train, test, structural (including `description_length`), and timing columns, plus `is_input_complete_rate`.

---

## 7. Diagnostic Plots (`src/plot_results.py`)

`src/plot_results.py` generates 300-DPI PNG summaries from any `*_summary.csv` file while enforcing **zero silent averaging** over `feature_order`, `alergia_eps`, or `discretization` (via explicit CLI filters `--feature-order`, `--discretization`, `--alergia-eps` or separate panels/curves):
1. **Pareto Complexity vs. Accuracy (`plot_pareto_complexity_accuracy`)**: log-scaled `description_length_mean` in bits (falling back to `n_states_mean` only when `description_length_mean` is absent) vs. `accuracy_reject_as_wrong_mean`, stratified by `discretization` rows × `dataset` columns, drawing separate Horizontal and Vertical Pareto frontiers and a horizontal `DT (Raw)` reference line.
2. **Horizontal Encoding Comparison (`plot_encoding_comparison`)**: three-row grouped bar charts comparing `binary`, `gray`, and `symbolic` across learners (including separate bars per Alergia `eps` when multiple exist), stratified into separate `(dataset, discretization)` panels and explicitly filtered by `feature_order`, plotting `Mean Test Accuracy (Reject = Wrong)` (row 1), `Mean Description Length (bits)` (row 2, omitted on legacy CSVs without `description_length_mean`), and `Mean Automaton Size (Number of States)` (row 3) without overlapping bar-top text labels.
3. **Discretization Granularity (`plot_n_bins_effect`)**: horizontal accuracy (± pooled 1 SD weighted by `n_runs`) and rejection rate across `n_bins`, stratified by `(dataset, discretization)` panels and distinct curves per Alergia `eps`.
4. **Horizontal vs. Vertical Effective-Resolution Comparison (`plot_vertical_vs_horizontal`)**: automatically generated whenever `vertical_tuple` or `vertical_flat` rows are present.
   - **Effective per-feature resolution $L$**: horizontal $L = \text{n\_bins}$; vertical $L = \text{base}^{\text{precision}}$.
   - **Stratified grid layout**: rows = `rpni_moore` and each distinct `alergia` (`eps`), columns = `(dataset, discretization)` — every plotted point corresponds to a single unique summary row (zero averaging).
   - **Sparsity / rejection callouts**: factual `rej XX%` labels appear on points with `rejection_rate_mean >= 0.10`.
5. **Feature Order Comparison (`plot_feature_order_comparison`)**: automatically generated when multiple `feature_order` values are present and `--feature-order` is not pinned; uses a two-row layout across the same `(dataset, discretization)` columns and learners (including separated Alergia `eps`), plotting `Mean Test Accuracy (Reject = Wrong)` on the top row and `Mean Description Length (bits)` (`description_length_mean`, falling back to `n_states_mean` only if absent) on the bottom row for `original`, `mutual_info`, and `random`.

---

## 8. Unit Testing Suite (`tests/`)

In accordance with `AGENTS.md`, every pipeline module is covered by deterministic unit tests in `tests/`:
- `tests/test_datasets.py`: stratified single split and K-Fold coverage, stratification preservation, and `random_seed` determinism.
- `tests/test_encoders.py`: Gray code 1-bit adjacency, `uniform`/`quantile`/`kmeans` leakage isolation, exact bin-matrix parity between horizontal `BaseEncoder` and `VerticalPositionalEncoder` at equal `(L, strategy, fold)`, and leakage-free `compute_feature_order` (`original`, `mutual_info` tie-breaking, `random`).
- `tests/test_learners_metrics.py`: dual rejection fallback policies (`majority_fallback`, `reject_as_wrong`), `compute_conflict_rate`, exact bit-level `description_length` formulas (DFA/Moore, Alergia, `decision_tree_discretized`, `None` for raw), BFS `max_depth`, `transition_density`, learner collision/rejection handling, and exclusion of `random_seed` from `get_hyperparams()`.
- `tests/test_run_experiment.py`: synthetic end-to-end `kfold` and `single_split` runs, zero-leakage spies for encoders and `compute_feature_order`, multiclass `rpni_dfa` skip, DecisionTree deduplication (`feature_order="original"` only), multi-seed Repeated K-Fold summary collapse (`n_seeds`, `n_runs`), multi-value CLI flags (`--seeds`, `--alergia-eps`, `--feature-orders`), and non-overwriting CSV persistence.
- `tests/test_plot_results.py`: Pareto frontier logic, `description_length_mean` axis with neutral annotations (no `"Best"` labels), `compute_pooled_std`, `compute_effective_resolution`, stratified rendering with zero silent averaging across Plots 1–5, and 300-DPI PNG export.
