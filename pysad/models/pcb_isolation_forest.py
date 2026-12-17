from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.explainability.treeshap import treeshap_ensemble


class PCBIsolationForest(BaseModel):
    r"""Score instances with PCB-iForest :cite:`heigl2021improvement`.

    The first full window builds the forest. Each tree gets a performance
    counter. A counter gains one when the tree agrees with the ensemble at
    threshold 0.5. Otherwise, it loses one. NDKSWIN tests the latest window
    for drift. After drift, the forest replaces only trees with negative
    counters and resets all counters. Other trees keep their splits.

    This model follows Algorithm 1 and Section 4.1 of the paper. The ensemble
    score is the mean of the tree scores. Higher scores indicate more anomalous
    instances. Each tree uses ``2 ** (-path_length / c(window_size))``.
    The path includes the standard isolation forest correction for leaf size.
    For ``n > 2``, ``c(n) = 2 * (log(n - 1) + gamma) - 2 * (n - 1) / n``.
    For one or two points, ``c(1) = 0`` and ``c(2) = 1``.

    Base learner:
        Section 4.3 permits different base learners. This model builds classic
        axis-parallel isolation trees directly on the full window without
        bootstrap sampling and stops at depth ``ceil(log2(window_size))``. This
        model exposes neither the EIF splits nor the IBFS feature scores from
        the paper's two experimental variants.

    Paper and reference choices:
        Algorithm 1 uses threshold 0.5 for counter updates. This model follows
        that rule. Section 4.2 also mentions comparisons with the ensemble
        score. A tree score of exactly 0.5 loses one counter unit.

        NDKSWIN :cite:`togbe2021anomalies` compares the latest ``stat_size``
        rows with equally many older rows drawn without replacement.
        Each feature uses its own sample. Drift occurs if any feature's KS
        distance exceeds ``sqrt(-log(alpha) / stat_size)``, as Section 4.1
        specifies. The window keeps all recent rows after drift for tree fitting.

        The `MIT-licensed NDKSWIN reference from Elmecio
        <https://github.com/Elmecio/IForestASD_based_methods_in_scikit_Multiflow/blob/main/source/ndkswin.py>`_
        uses sampled dimensions, sampled arrivals, sampling with replacement,
        and a p-value test.
        It also truncates its own window after drift. This model follows
        Section 4.1 instead. Thus, drift times can differ from that reference.

    PySAD behavior:
        ``fit_score_partial`` scores before learning. ``score_partial`` never
        updates counters or random state. ``fit_partial`` updates counters
        before testing for drift. Scores are 0.0 until the first window fills.
        The model copies fitted inputs. Memory and per-instance work stay
        bounded as the stream grows. Tree rebuilding costs depend on the
        fixed window size and tree count.

    Args:
        num_trees (int): Number of trees (Default=100).
        window_size (int): Number of recent instances. This must be at least
            ``2 * stat_size`` (Default=200).
        stat_size (int): Number of recent rows in each KS comparison
            (Default=30).
        alpha (float): KS significance level in (0, 1) (Default=0.01).
        random_state (int, np.random.RandomState, or None): Random seed or
            generator. None uses NumPy's global state (Default=None).

    Attributes:
        performance_counters_ (np.int64 array of shape (num_trees,)): Tree
            agreement counts since initialization or the latest drift.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import PCBIsolationForest
        >>> rng = np.random.default_rng(0)
        >>> model = PCBIsolationForest(num_trees=20, window_size=24, stat_size=6, random_state=0)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(30, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        num_trees: int = 100,
        window_size: int = 200,
        stat_size: int = 30,
        alpha: float = 0.01,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        if num_trees < 1:
            raise ValueError("num_trees must be positive.")
        if window_size < 2 * stat_size:
            raise ValueError("window_size must be at least 2 * stat_size.")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        self.num_trees = num_trees
        self.window_size = window_size
        self.stat_size = stat_size
        self.alpha = alpha
        self.random_state = random_state
        self.rng_ = check_random_state(random_state)
        self._py_performance_counters: NDArray[np.int64] = np.zeros(num_trees, dtype=np.int64)
        self._py_window: NDArray[Any] | None = None
        self._count = 0
        self._threshold = math.sqrt(-math.log(alpha) / stat_size)
        self._depth_limit = math.ceil(math.log2(window_size))
        # A binary tree with w leaves has at most 2w - 1 nodes.
        shape = (num_trees, 2 * window_size - 1)
        self._features_ = np.zeros(shape, dtype=np.intp)
        self._left_ = np.zeros(shape, dtype=np.intp)
        self._right_ = np.zeros(shape, dtype=np.intp)
        self._splits_ = np.zeros(shape)
        self._paths_ = np.zeros(shape)
        self._n_samples_ = np.zeros(shape, dtype=np.intp)
        self._sizes_ = np.zeros(num_trees, dtype=np.intp)
        self._indices = np.arange(num_trees)
        counts = np.arange(window_size + 1, dtype=float)
        self._correction = np.zeros(window_size + 1)
        self._correction[2] = 1.0
        self._correction[3:] = (
            2 * (np.log(counts[3:] - 1) + np.euler_gamma) - 2 * (counts[3:] - 1) / counts[3:]
        )
        self._rust_engine = (
            _kernels.PcbIsolationForestEngine(
                num_trees=int(num_trees),
                window_size=int(window_size),
                stat_size=int(stat_size),
                alpha=float(alpha),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.PcbIsolationForestEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    @property
    def performance_counters_(self) -> NDArray[np.int64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr: NDArray[np.int64] = np.asarray(
                self._rust_engine.performance_counters(), dtype=np.int64
            )
            return arr
        return self._py_performance_counters

    @performance_counters_.setter
    def performance_counters_(self, value: NDArray[np.int64]) -> None:
        self._py_performance_counters = value

    @property
    def window_(self) -> NDArray[Any] | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            res: NDArray[Any] | None = self._rust_engine.window()
            return res
        return self._py_window

    @window_.setter
    def window_(self, value: NDArray[Any] | None) -> None:
        self._py_window = value

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self.rng_ is np.random.mtrand._rand:
            state["rng_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.rng_ = check_random_state(self.rng_)

    def _build_node(
        self,
        tree_idx: int,
        node_idx: int,
        depth: int,
        rows: NDArray[np.intp],
        window: NDArray[np.float64],
        num_features: int,
    ) -> int:
        n = rows.size
        self._n_samples_[tree_idx, node_idx] = n
        self._paths_[tree_idx, node_idx] = depth + self._correction[n]
        if depth >= self._depth_limit or n <= 1:
            self._features_[tree_idx, node_idx] = 0
            self._left_[tree_idx, node_idx] = -1
            self._right_[tree_idx, node_idx] = -1
            self._splits_[tree_idx, node_idx] = 0.0
            return node_idx + 1

        cand = list(range(num_features))
        rem = num_features
        chosen_f = -1
        lo = 0.0
        hi = 0.0
        while rem > 0:
            pick = int(self.rng_.randint(0, rem))
            f = cand[pick]
            cand[pick] = cand[rem - 1]
            rem -= 1
            col = window[rows, f]
            c_lo = float(col.min())
            c_hi = float(col.max())
            if c_lo < c_hi:
                chosen_f = f
                lo = c_lo
                hi = c_hi
                break

        if chosen_f < 0:
            self._features_[tree_idx, node_idx] = 0
            self._left_[tree_idx, node_idx] = -1
            self._right_[tree_idx, node_idx] = -1
            self._splits_[tree_idx, node_idx] = 0.0
            return node_idx + 1

        thr = lo + (hi - lo) * float(self.rng_.uniform())
        left_mask = window[rows, chosen_f] <= thr
        left_rows = rows[left_mask]
        right_rows = rows[~left_mask]
        if left_rows.size == 0 or right_rows.size == 0:
            self._features_[tree_idx, node_idx] = 0
            self._left_[tree_idx, node_idx] = -1
            self._right_[tree_idx, node_idx] = -1
            self._splits_[tree_idx, node_idx] = 0.0
            return node_idx + 1

        left_id = node_idx + 1
        right_id = self._build_node(tree_idx, left_id, depth + 1, left_rows, window, num_features)
        end_id = self._build_node(tree_idx, right_id, depth + 1, right_rows, window, num_features)
        self._features_[tree_idx, node_idx] = chosen_f
        self._splits_[tree_idx, node_idx] = thr
        self._left_[tree_idx, node_idx] = left_id
        self._right_[tree_idx, node_idx] = right_id
        return end_id

    def _build(self, indices: NDArray[Any]) -> None:
        if not len(indices):
            return
        if self._py_window is None:
            raise RuntimeError("Window is not initialized.")
        rows = np.arange(self.window_size, dtype=np.intp)
        num_features = self._py_window.shape[1]
        for i in indices:
            self._sizes_[i] = self._build_node(int(i), 0, 0, rows, self._py_window, num_features)

    def _drift(self) -> bool:
        if self._py_window is None:
            raise RuntimeError("Window is not initialized.")
        recent = np.sort(self._py_window[-self.stat_size :], axis=0)
        for j in range(self._py_window.shape[1]):
            rows = self.rng_.choice(
                self.window_size - self.stat_size, size=self.stat_size, replace=False
            )
            older = np.sort(self._py_window[rows, j])
            points = np.concatenate((older, recent[:, j]))
            gaps = older.searchsorted(points, side="right") - recent[:, j].searchsorted(
                points, side="right"
            )
            if np.abs(gaps).max() / self.stat_size > self._threshold:
                return True
        return False

    def _scores(self, X: NDArray[Any]) -> NDArray[Any]:
        x = np.asarray(X, dtype=np.float64)
        nodes: NDArray[Any] = np.zeros(self.num_trees, dtype=np.intp)
        # Track one node per tree. Leaves keep their index.
        for _ in range(self._depth_limit):
            left = self._left_[self._indices, nodes]
            branch = np.where(
                x[self._features_[self._indices, nodes]] <= self._splits_[self._indices, nodes],
                left,
                self._right_[self._indices, nodes],
            )
            nodes = np.where(left == -1, nodes, branch)
        scores: NDArray[Any] = np.exp2(
            -self._paths_[self._indices, nodes] / self._correction[self.window_size]
        )
        return scores

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> PCBIsolationForest:
        """Learn one instance and replace weak trees after drift.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to learn.
            y (int or None): Ignored (Default=None).

        Returns:
            PCBIsolationForest: self.
        """
        if self._rust_engine is not None:
            _kernels.sync_rust_rng(self, self._rust_engine)
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if _kernels._verify_active:
                self._fit_partial_py(arr, y)
            return self
        return self._fit_partial_py(X, y)

    def _fit_partial_py(self, X: NDArray[Any], y: int | None = None) -> PCBIsolationForest:
        if self._py_window is None:
            self._py_window = np.empty((self.window_size, len(X)))
        if self._count < self.window_size:
            self._py_window[self._count] = X
            self._count += 1
            if self._count == self.window_size:
                self._build(self._indices)
            return self
        scores = self._scores(X)
        agree = scores > 0.5 if scores.mean() > 0.5 else scores < 0.5
        self._py_performance_counters += np.where(agree, 1, -1)
        self._py_window[:-1] = self._py_window[1:]
        self._py_window[-1] = X
        if self._drift():
            self._build(np.flatnonzero(self._py_performance_counters < 0))
            self._py_performance_counters.fill(0)
        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Score an instance without changing the forest.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to score.

        Returns:
            float: Mean tree score in [0, 1], or 0.0 before initialization. Higher scores
                represent more anomalous instances.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if _kernels._verify_active:
                s_py = self._score_partial_py(arr)
                assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                    f"PCBIsolationForest verify: {s_rs} vs {s_py}"
                )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[Any]) -> float:
        if self._count < self.window_size:
            return 0.0
        return float(self._scores(X).mean())

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        """Score and learn one instance in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            _kernels.sync_rust_rng(self, self._rust_engine)
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def fit(self, X: Any, y: Any = None) -> PCBIsolationForest:
        """Fits a batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X)) is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)), dtype=np.float64
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)

    def score_explain_partial(self, X: NDArray[Any]) -> tuple[float, NDArray[np.float64]]:
        """Return the anomaly score and per-feature TreeSHAP attributions for ``X``.

        Attributions explain the negated normalized isolation path length across the forest so
        positive values indicate features that increase anomalousness. Axis-parallel trees route
        ``x[f] <= threshold`` left whereas TreeSHAP uses ``<``, so exact threshold ties follow
        ``<`` routing. Returns ``(0.0, zeros)`` before the first window fills.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to score and explain.

        Returns:
            tuple: ``(score, shap_values)`` without changing the forest.

        Raises:
            ValueError: If ``X`` holds NaN.
        """
        x = np.asarray(X, dtype=np.float64).ravel()
        if bool(np.isnan(x).any()):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if self._rust_engine is not None and not _kernels._verify_active:
            if int(self._rust_engine.count) < self.window_size:
                return 0.0, np.zeros(x.shape[0], dtype=np.float64)
            score = self.score_partial(x)
            feat_arr, left_arr, right_arr, splits_arr, paths_arr, n_samp_arr, sizes_arr = (
                self._rust_engine.get_trees()
            )
        else:
            if self._count < self.window_size:
                return 0.0, np.zeros(x.shape[0], dtype=np.float64)
            score = self.score_partial(x)
            feat_arr = self._features_
            left_arr = self._left_
            right_arr = self._right_
            splits_arr = self._splits_
            paths_arr = self._paths_
            n_samp_arr = self._n_samples_
            sizes_arr = self._sizes_

        denom = float(self._correction[self.window_size])
        trees_features: list[NDArray[np.intp]] = []
        trees_thresholds: list[NDArray[np.float64]] = []
        trees_left: list[NDArray[np.intp]] = []
        trees_right: list[NDArray[np.intp]] = []
        trees_values: list[NDArray[np.float64]] = []
        trees_fracs: list[NDArray[np.float64]] = []

        for i in range(self.num_trees):
            sz = int(sizes_arr[i])
            left = np.asarray(left_arr[i, :sz], dtype=np.intp)
            right = np.asarray(right_arr[i, :sz], dtype=np.intp)
            is_leaf = left < 0
            n_samp = np.asarray(n_samp_arr[i, :sz], dtype=np.intp)
            left_fracs = np.full(sz, 0.5, dtype=np.float64)
            internal = ~is_leaf
            if bool(internal.any()):
                lc = left[internal]
                rc = right[internal]
                tot = n_samp[lc] + n_samp[rc]
                left_fracs[internal] = np.where(tot > 0, n_samp[lc] / np.maximum(tot, 1), 0.5)

            trees_features.append(
                np.where(is_leaf, -1, np.asarray(feat_arr[i, :sz], dtype=np.intp))
            )
            trees_thresholds.append(np.asarray(splits_arr[i, :sz], dtype=np.float64))
            trees_left.append(left)
            trees_right.append(right)
            trees_values.append(np.where(is_leaf, -np.asarray(paths_arr[i, :sz]) / denom, 0.0))
            trees_fracs.append(left_fracs)

        shap_values = treeshap_ensemble(
            x,
            trees_features,
            trees_thresholds,
            trees_left,
            trees_right,
            trees_values,
            x.shape[0],
            trees_left_fractions=trees_fracs,
        )
        return score, shap_values

    def explain_partial(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Return per-feature TreeSHAP attributions for ``X`` without changing the forest.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to explain.

        Returns:
            np.float64 array of shape (num_features,): Per-feature SHAP values.

        Raises:
            ValueError: If ``X`` holds NaN.
        """
        return self.score_explain_partial(X)[1]
