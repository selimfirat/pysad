from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from sklearn.utils import check_random_state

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
        Section 4.3 permits different base learners. This model uses classic
        axis-parallel isolation trees through scikit-learn's BSD-licensed
        ``IsolationForest``. Each tree uses the full window without bootstrap
        sampling and stops at depth ``ceil(log2(window_size))``. This model
        exposes neither the EIF splits nor the IBFS feature scores from the
        paper's two experimental variants. Scikit-learn converts training
        values to float32. Scoring uses the same conversion.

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
        self.performance_counters_ = np.zeros(num_trees, dtype=np.int64)
        self.window_: NDArray[Any] | None = None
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

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self.rng_ is np.random.mtrand._rand:
            state["rng_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.rng_ = check_random_state(self.rng_)

    def _build(self, indices: NDArray[Any]) -> None:
        if not len(indices):
            return
        forest = IsolationForest(
            n_estimators=len(indices),
            max_samples=self.window_size,
            random_state=self.rng_,
        ).fit(self.window_)
        for i, estimator in zip(indices, forest.estimators_, strict=True):
            tree = estimator.tree_
            size = tree.node_count
            self._features_[i, :size] = np.maximum(tree.feature, 0)
            self._left_[i, :size] = tree.children_left
            self._right_[i, :size] = tree.children_right
            self._splits_[i, :size] = tree.threshold
            self._paths_[i, :size] = (
                tree.compute_node_depths() - 1 + self._correction[tree.n_node_samples]
            )
            self._n_samples_[i, :size] = tree.n_node_samples
            self._sizes_[i] = size

    def _drift(self) -> bool:
        if self.window_ is None:
            raise RuntimeError("Window is not initialized.")
        recent = np.sort(self.window_[-self.stat_size :], axis=0)
        for j in range(self.window_.shape[1]):
            rows = self.rng_.choice(
                self.window_size - self.stat_size, size=self.stat_size, replace=False
            )
            older = np.sort(self.window_[rows, j])
            points = np.concatenate((older, recent[:, j]))
            gaps = older.searchsorted(points, side="right") - recent[:, j].searchsorted(
                points, side="right"
            )
            if np.abs(gaps).max() / self.stat_size > self._threshold:
                return True
        return False

    def _scores(self, X: NDArray[Any]) -> NDArray[Any]:
        x = np.asarray(X, dtype=np.float32)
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
        if self.window_ is None:
            self.window_ = np.empty((self.window_size, len(X)))
        if self._count < self.window_size:
            self.window_[self._count] = X
            self._count += 1
            if self._count == self.window_size:
                self._build(self._indices)
            return self
        scores = self._scores(X)
        agree = scores > 0.5 if scores.mean() > 0.5 else scores < 0.5
        self.performance_counters_ += np.where(agree, 1, -1)
        self.window_[:-1] = self.window_[1:]
        self.window_[-1] = X
        if self._drift():
            self._build(np.flatnonzero(self.performance_counters_ < 0))
            self.performance_counters_.fill(0)
        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Score an instance without changing the forest.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to score.

        Returns:
            float: Mean tree score in [0, 1], or 0.0 before initialization. Higher scores
                represent more anomalous instances.
        """
        if self._count < self.window_size:
            return 0.0
        return float(self._scores(X).mean())

    def score_explain_partial(self, X: NDArray[Any]) -> tuple[float, NDArray[np.float64]]:
        """Return the anomaly score and per-feature TreeSHAP attributions for ``X``.

        Attributions explain the negated normalized isolation path length across the forest so
        positive values indicate features that increase anomalousness. Scikit-learn trees route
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
        if self._count < self.window_size:
            return 0.0, np.zeros(x.shape[0], dtype=np.float64)

        score = self.score_partial(x)
        x_eval = np.asarray(x, dtype=np.float32).astype(np.float64)
        denom = float(self._correction[self.window_size])
        trees_features: list[NDArray[np.intp]] = []
        trees_thresholds: list[NDArray[np.float64]] = []
        trees_left: list[NDArray[np.intp]] = []
        trees_right: list[NDArray[np.intp]] = []
        trees_values: list[NDArray[np.float64]] = []
        trees_fracs: list[NDArray[np.float64]] = []

        for i in range(self.num_trees):
            sz = int(self._sizes_[i])
            left = self._left_[i, :sz]
            right = self._right_[i, :sz]
            is_leaf = left < 0
            n_samp = self._n_samples_[i, :sz]
            left_fracs = np.full(sz, 0.5, dtype=np.float64)
            internal = ~is_leaf
            if bool(internal.any()):
                lc = left[internal]
                rc = right[internal]
                tot = n_samp[lc] + n_samp[rc]
                left_fracs[internal] = np.where(tot > 0, n_samp[lc] / np.maximum(tot, 1), 0.5)

            trees_features.append(np.where(is_leaf, -1, self._features_[i, :sz]))
            trees_thresholds.append(self._splits_[i, :sz].astype(np.float64))
            trees_left.append(left.astype(np.intp))
            trees_right.append(right.astype(np.intp))
            trees_values.append(np.where(is_leaf, -self._paths_[i, :sz] / denom, 0.0))
            trees_fracs.append(left_fracs)

        shap_values = treeshap_ensemble(
            x_eval,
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
