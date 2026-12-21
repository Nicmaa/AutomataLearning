# DESIGN.md — Architecture of `learners.py`, `metrics.py`, and `run_experiment.py`

This document formalizes the architectural, mathematical, and experimental design decisions agreed upon prior to implementing `src/learners.py`, `src/metrics.py`, `src/run_experiment.py`, and the K-Fold extension in `src/datasets.py`.

Every decision adheres to the non-negotiable scientific and engineering rules in `AGENTS.md`: **zero data leakage**, **deterministic reproducibility via `random_seed`**, **explicit handling of rejected strings**, **full experiment traceability**, and **unit test coverage**.

---

## 1. Architecture and Module Interfaces

### 1.1 Decoupling Principle
Modules maintain strict separation of concerns:
- `src/datasets.py`: UCI dataset loading and stratified split generation (single split and K-Fold), performing no preprocessing.
- `src/encoders.py`: Discretization and string/sequence encoding (`BaseEncoder`: `BinaryEncoder`, `GrayCodeEncoder`, `SymbolicEncoder`), unchanged.
- `src/learners.py`: Unified wrappers for passive `aalpy` algorithms (`RPNI-DFA`, `RPNI-Moore`, `Alergia`) and `DecisionTreeClassifier` baselines, **decoupled from the encoder**.
- `src/metrics.py`: Pure, unit-testable computation of performance metrics (train and test, including rejection fallback policies) and structural metrics.
- `src/run_experiment.py`: Controlled experiment runner that strictly enforces `encoder.fit(X_train)` inside each split/fold, routes each learner's declared input representation, collects metrics and timings, and writes logs to `results/`.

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
```

Abstract base class `BaseLearner(ABC)`:
- `name: str` — canonical learner identifier used in logs (e.g., `"rpni_dfa"`, `"rpni_moore"`, `"alergia"`, `"decision_tree_discretized"`, `"decision_tree_raw"`).
- `input_representation: InputRepresentation` — declarative property telling the runner what representation to pass to `fit`/`predict`:
  - `"sequences"`: `list[tuple[str, ...]]` produced by `encoder.transform_sequences(X)` (used by `RPNIDFALearner`, `RPNIMooreLearner`, `AlergiaLearner`).
  - `"discretized"`: integer `np.ndarray` produced by `encoder.discretize(X)` (used by `DecisionTreeLearner` in discretized mode).
  - `"raw"`: original continuous `np.ndarray` `X` (used by `DecisionTreeLearner` in raw mode).
- `supports_multiclass: bool` — `False` for `RPNIDFALearner`, `True` for all other learners.
- `alphabet_size: int | None` — theoretical encoder alphabet size $|\Sigma|$, passed to sequence learners for normalized `transition_density` computation.
- `is_fitted: bool` — fitted state (calling `predict` or `get_structural_metrics` before `fit` raises `NotFittedError`).
- `train_conflict_rate: float` — fraction of training samples involved in label collisions after discretization (`0.0` for Alergia and DecisionTree).
- `fit(X, y) -> Self` — trains the model exclusively on training data.
- `predict(X) -> PredictionResult` — returns predictions and an explicit rejection mask without crashing on unseen sequences.
- `get_structural_metrics() -> StructuralMetrics` — returns the structural metrics of the fitted model.
- `get_hyperparams() -> dict[str, Any]` — JSON-serializable dictionary of the learner's effective hyperparameters.

Factory `create_learner(name: str, ...) -> BaseLearner` instantiates learners from configuration.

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
- `train_conflict_rate` is computed and exposed as:
  $$\text{train\_conflict\_rate} = \frac{\text{number of samples in } X_{\text{train}} \text{ whose sequence has } \ge 2 \text{ distinct labels}}{|X_{\text{train}}|}$$

**Rationale:** Ensures `run_RPNI` always receives deterministic training data and never returns `None` due to discretization collisions, while explicitly quantifying the separability loss introduced by binning.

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
  - Let $|\Sigma| = \text{len}(\text{encoder.alphabet})$ be the **theoretical alphabet size of the encoder** (`2` for `BinaryEncoder` and `GrayCodeEncoder`, `n_bins` for `SymbolicEncoder`). Using the theoretical $|\Sigma|$ (rather than only symbols observed in the training fold) keeps the denominator invariant and directly comparable across folds and discretization strategies.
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

All empirical parameters (`datasets`, `seeds`, `n_bins_list`, `discretization_strategies`, `encodings`, `learners`, RPNI/Alergia/DecisionTree-specific hyperparameters, `validation_mode`, `n_splits`, `test_size`, `val_size`) are exposed as structured configuration (dataclass + CLI flags).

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
| **Configuration** | `dataset`, `validation_mode`, `n_splits`, `fold_idx`, `random_seed`, `n_bins`, `discretization`, `encoding`, `alphabet_size`, `learner`, `hyperparams_json` |
| **Train Performance** | `n_train_samples`, `train_conflict_rate`, `train_accuracy`, `train_f1_macro`, `train_rejection_rate` |
| **Test Performance** | `n_test_samples`, `n_accepted`, `n_rejected`, `rejection_rate`, `accuracy_majority_fallback`, `f1_macro_majority_fallback`, `accuracy_reject_as_wrong`, `f1_macro_reject_as_wrong`, `accepted_accuracy`, `accepted_f1_macro` |
| **Structural Metrics** | `n_states`, `n_transitions`, `max_depth`, `transition_density`, `is_input_complete` |
| **Timings** | `train_time_s`, `predict_time_s` |

Schema notes:
- `git_commit`: short commit hash obtained via `git rev-parse --short HEAD` (falling back to `"unknown"` outside a git repo, with a `"-dirty"` suffix if uncommitted changes exist).
- `hyperparams_json`: key-sorted JSON string (`json.dumps(..., sort_keys=True)`) holding learner-specific hyperparameters (e.g., `{"algorithm": "gsm", "input_completeness": null}` for RPNI, `{"eps": 0.05, "use_class_priors": true}` for Alergia, `{"max_depth": null, "min_samples_leaf": 1}` for DecisionTree).
- In `*_summary.csv`, rows are grouped by `(dataset, validation_mode, n_splits, random_seed, n_bins, discretization, encoding, alphabet_size, learner, hyperparams_json)` and report `mean` and `std` across folds for all numeric train, test, structural, and timing columns.

---

## 7. Unit Testing Plan (`tests/`)

In accordance with the testing mandate in `AGENTS.md`, implementation will include comprehensive unit tests for every new component:
- `tests/test_datasets.py`: extend for `stratified_kfold_splits` (disjoint full dataset coverage, per-fold stratification preservation, deterministic output under `random_seed`).
- `tests/test_metrics.py`:
  - known exact outputs for both fallback policies (`majority_fallback` and `reject_as_wrong`, including `f1_macro_reject_as_wrong` behavior with sentinel `-1`);
  - edge cases: `rejection_rate == 0.0`, `rejection_rate == 1.0` (`accepted_*` = `NaN`), imbalanced classes;
  - structural metrics on synthetic automata with known ground truth (acyclic chain, cyclic automaton verifying BFS `max_depth`, incomplete vs. complete automaton where theoretical `alphabet_size` exceeds observed symbols, Alergia multi-MC aggregation, `DecisionTree`).
- `tests/test_learners.py`:
  - `RPNIDFALearner`: learning a known binary language, collision handling with `train_conflict_rate > 0`, `ValueError` on multiclass input, `rejected_mask` on incomplete automaton;
  - `RPNIMooreLearner`: multiclass (3-class) classification, collisions, and rejections;
  - `AlergiaLearner`: binary and multiclass classification (One-MC-per-class), MAP vs. MLE behavior, rejection when $P(x \mid M_c) = 0$ for all classes, aggregated structural metrics;
  - `DecisionTreeLearner`: `discretized` and `raw` modes, `rejection_rate == 0.0`, reproducibility with `random_seed`, `NotFittedError` before `fit`.
- `tests/test_run_experiment.py`:
  - end-to-end smoke test on a synthetic dataset (no UCI network calls) in both `kfold` and `single_split` modes;
  - verification of zero data leakage, controlled skip of `rpni_dfa` on 3 classes, deduplication of `decision_tree_discretized` (across `encoding`) and `decision_tree_raw` (across discretization/encoding), presence of all expected CSV columns (including train metrics and `alphabet_size`), and non-overwriting file persistence.
