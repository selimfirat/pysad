# Adapted from ineveLoppiliF/Online-Isolation-Forest (revision e528c86).
# MIT License
#
# Copyright (c) 2025 Filippo Leveni
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import math
from collections import deque
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.explainability import treeshap_ensemble


def _path_length(num_samples: float, max_leaf_samples: int, inv_log: float) -> float:
    if num_samples <= max_leaf_samples:
        return 0.0
    return math.log(num_samples / max_leaf_samples) * inv_log


class _OnlineIsolationNode:
    __slots__ = (
        "children",
        "data_size",
        "depth",
        "dim",
        "max_values",
        "min_values",
        "slot",
        "split_val",
        "split_values",
        "threshold",
    )

    def __init__(self, data: NDArray[Any], depth: int, threshold: int) -> None:
        self.data_size = len(data)
        self.depth = depth
        self.threshold = threshold
        self.min_values = data.min(axis=0, initial=np.inf)
        self.max_values = data.max(axis=0, initial=-np.inf)
        self.children: list[_OnlineIsolationNode] | None = None
        self.dim = 0
        self.split_val = 0.0
        self.split_values: NDArray[Any] | None = None
        self.slot = 0

    def child_index(self, X: NDArray[Any]) -> int:
        if self.split_values is None or len(self.split_values) == 1:
            return 1 if X[self.dim] >= self.split_val else 0
        return int(np.searchsorted(self.split_values, X[self.dim], side="right"))


class _OnlineIsolationTree:
    def __init__(
        self, max_leaf_samples: int, growth_criterion: str, subsample: float, branching_factor: int
    ) -> None:
        self.max_leaf_samples = max_leaf_samples
        self.growth_criterion = growth_criterion
        self._adaptive = growth_criterion == "adaptive"
        self.subsample = subsample
        self.branching_factor = branching_factor
        self._inv_log = 1.0 / math.log(2 * branching_factor)
        self.data_size = 0
        self.depth_limit = 0.0
        self._settled_limit = 0
        self.root: _OnlineIsolationNode | None = None
        self.max_depth = 0
        self.node_count = 0

    def _threshold(self, depth: int) -> int:
        return self.max_leaf_samples << depth if self._adaptive else self.max_leaf_samples

    def learn_one(
        self, X: NDArray[Any], rng: np.random.RandomState
    ) -> tuple[bool, bool, _OnlineIsolationNode | None]:
        """Returns (selected, structure_changed, touched_leaf)."""
        if rng.random_sample() >= self.subsample:
            return False, False, None
        self.data_size += 1
        self.depth_limit = _path_length(
            num_samples=self.data_size,
            max_leaf_samples=self.max_leaf_samples,
            inv_log=self._inv_log,
        )
        if self.root is None:
            self.root = self._build(X[None, :], depth=0, rng=rng)
            self._settled_limit = math.ceil(self.depth_limit)
            return True, True, None

        ceil_limit = math.ceil(self.depth_limit)
        if ceil_limit > self._settled_limit:
            self.root, changed = self._learn_all(self.root, X, rng)
            self._settled_limit = ceil_limit
            if changed:
                return True, True, None
            # Find the leaf that X reached so its packed leaf_pl updates cleanly.
            curr = self.root
            while curr.children is not None:
                curr = curr.children[curr.child_index(X)]
            return True, False, curr

        return self._learn_path(X, rng)

    @staticmethod
    def _searchsorted_child(node: _OnlineIsolationNode, X: NDArray[Any]) -> int:
        """Select a non-binary node child index from sorted split thresholds."""
        if node.split_values is None:
            raise RuntimeError("Non-binary node is missing split_values.")
        return int(np.searchsorted(node.split_values, X[node.dim], side="right"))

    def _maybe_split_leaf(
        self,
        curr: _OnlineIsolationNode,
        parent: _OnlineIsolationNode | None,
        child_idx: int,
        rng: np.random.RandomState,
    ) -> tuple[bool, bool, _OnlineIsolationNode | None]:
        """Split a leaf when it reaches the threshold below depth_limit."""
        if curr.data_size < curr.threshold or curr.depth >= self.depth_limit:
            return True, False, curr
        samples = rng.uniform(
            low=curr.min_values,
            high=curr.max_values,
            size=(curr.data_size, len(curr.min_values)),
        )
        rebuilt = self._build(samples, curr.depth, rng)
        if parent is None:
            self.root = rebuilt
        elif parent.children is not None:
            parent.children[child_idx] = rebuilt
        return True, True, None

    def _learn_path(
        self, X: NDArray[Any], rng: np.random.RandomState
    ) -> tuple[bool, bool, _OnlineIsolationNode | None]:
        curr = self.root
        if curr is None:
            raise RuntimeError("Tree root is not initialized.")
        parent: _OnlineIsolationNode | None = None
        child_idx = 0
        binary = self.branching_factor == 2
        while curr.children is not None:
            curr.data_size += 1
            parent = curr
            if binary:
                child_idx = 1 if X[curr.dim] >= curr.split_val else 0
            else:
                child_idx = self._searchsorted_child(curr, X)
            curr = curr.children[child_idx]

        curr.data_size += 1
        np.minimum(curr.min_values, X, out=curr.min_values)
        np.maximum(curr.max_values, X, out=curr.max_values)
        return self._maybe_split_leaf(curr, parent, child_idx, rng)

    def _learn_all(
        self, node: _OnlineIsolationNode, X: NDArray[Any] | None, rng: np.random.RandomState
    ) -> tuple[_OnlineIsolationNode, bool]:
        if X is not None:
            node.data_size += 1
        if node.children is None:
            if X is not None:
                np.minimum(node.min_values, X, out=node.min_values)
                np.maximum(node.max_values, X, out=node.max_values)
            if node.data_size >= node.threshold and node.depth < self.depth_limit:
                samples = rng.uniform(
                    low=node.min_values,
                    high=node.max_values,
                    size=(node.data_size, len(node.min_values)),
                )
                return self._build(samples, node.depth, rng), True
            return node, False

        index = node.child_index(X) if X is not None else -1
        # The reference revisits empty branches too: a growing depth limit can
        # allow an existing leaf to split even without receiving this point.
        changed = False
        for i, child in enumerate(node.children):
            new_child, child_changed = self._learn_all(child, X if i == index else None, rng)
            node.children[i] = new_child
            if child_changed:
                changed = True
        return node, changed

    def _build(
        self, samples: NDArray[Any], depth: int, rng: np.random.RandomState
    ) -> _OnlineIsolationNode:
        threshold = self._threshold(depth)
        node = _OnlineIsolationNode(samples, depth, threshold)
        if node.data_size < threshold or depth >= self.depth_limit:
            return node
        node.dim = int(rng.choice(samples.shape[1]))
        if self.branching_factor == 2:
            val = float(
                rng.uniform(
                    low=node.min_values[node.dim],
                    high=node.max_values[node.dim],
                    size=1,
                )[0]
            )
            node.split_val = val
            col = samples[:, node.dim]
            right_mask = col >= val
            node.children = [
                self._build(samples[~right_mask], depth=depth + 1, rng=rng),
                self._build(samples[right_mask], depth=depth + 1, rng=rng),
            ]
        else:
            splits = np.sort(
                rng.uniform(
                    low=node.min_values[node.dim],
                    high=node.max_values[node.dim],
                    size=self.branching_factor - 1,
                )
            )
            node.split_values = splits
            node.split_val = float(splits[0])
            indices = np.searchsorted(splits, samples[:, node.dim], side="right")
            node.children = [
                self._build(samples[indices == i], depth=depth + 1, rng=rng)
                for i in range(self.branching_factor)
            ]
        return node

    def unlearn_one(
        self, X: NDArray[Any], rng: np.random.RandomState, selected: bool
    ) -> tuple[bool, _OnlineIsolationNode | None]:
        """Returns (structure_changed, touched_leaf)."""
        # Keep the reference's draw order, but expire the original selection.
        rng.random_sample()
        if not selected:
            return False, None
        self.data_size -= 1
        self.depth_limit = _path_length(
            num_samples=self.data_size,
            max_leaf_samples=self.max_leaf_samples,
            inv_log=self._inv_log,
        )
        self._settled_limit = min(self._settled_limit, math.ceil(self.depth_limit))
        if self.root is None:
            raise RuntimeError("Tree root is not initialized.")
        return self._unlearn(self.root, X)

    def _unlearn(
        self, node: _OnlineIsolationNode, X: NDArray[Any]
    ) -> tuple[bool, _OnlineIsolationNode | None]:
        binary = self.branching_factor == 2
        curr = node
        while True:
            curr.data_size -= 1
            children = curr.children
            if children is None:
                return False, curr
            if curr.data_size < curr.threshold:
                self._unbuild(curr)
                return True, None
            if binary:
                curr = children[1 if X[curr.dim] >= curr.split_val else 0]
            else:
                curr = children[self._searchsorted_child(curr, X)]

    def _refresh_bounds(self, node: _OnlineIsolationNode) -> None:
        children = node.children
        if children is None:
            return
        if len(children) == 2:
            c0, c1 = children[0], children[1]
            np.minimum(c0.min_values, c1.min_values, out=node.min_values)
            np.maximum(c0.max_values, c1.max_values, out=node.max_values)
        else:
            np.minimum.reduce([c.min_values for c in children], out=node.min_values)
            np.maximum.reduce([c.max_values for c in children], out=node.max_values)

    def _unbuild(self, node: _OnlineIsolationNode) -> None:
        if node.children is None:
            return
        for child in node.children:
            self._unbuild(child)
        self._refresh_bounds(node)
        node.children = None

    def predict_one(self, X: NDArray[Any]) -> float:
        node = self.root
        if node is None:
            return 0.0
        while (children := node.children) is not None:
            node = children[self._searchsorted_child(node, X)]
        return node.depth + _path_length(
            num_samples=node.data_size,
            max_leaf_samples=self.max_leaf_samples,
            inv_log=self._inv_log,
        )


class OnlineIsolationForest(BaseModel):
    r"""Scores instances with Online-iForest :cite:`leveni2024online`.

    Follows the `authors' reference implementation
    <https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1>`_,
    with fixed or adaptive growth, subsampling and multiway axis-parallel splits.
    Trees learn new points and forget expired points from a bounded window.
    With adaptive growth, a node at depth ``k`` splits after
    ``max_leaf_samples * 2**k`` observations; fixed growth uses
    ``max_leaf_samples`` at every depth. Higher scores are more anomalous.

    Differences from the paper, following the reference implementation:

    * The path correction is ``log(n / max_leaf_samples) / log(2 * branching_factor)``.
      With binary trees this is a base-4 logarithm, rather than the paper's
      base-2 logarithm. It is zero for counts below ``max_leaf_samples``.
      Fixed growth, nonbinary splits and subsampling are reference-code options
      outside the binary adaptive algorithm presented in the paper.
    * The depth limit uses each tree's active sample count. Score normalization
      uses the active window count times ``subsample``, rather than the paper's
      fixed window size. Learning precedes forgetting, so a tree can briefly
      hold ``window_size + 1`` points. Machine epsilon is added to the score
      denominator to handle initialization.
    * Rebuilding samples the node's current count ``h``, which can exceed the
      paper's split threshold. It draws those synthetic points before choosing
      the split, replaces the parent's bounds with synthetic bounds and can
      create several levels at once. The paper draws threshold-many samples
      after choosing the split and retains the parent's observed bounds.
    * All branches are revisited, including branches without the current point.
      Updates therefore visit all existing nodes, rather than only the point's
      path as in the paper; its path-only update complexity does not apply.
    * Forgetting refreshes internal bounds from all children. Removing a split
      recursively merges descendant supports. Algorithm 3 only updates support
      when removing a split and uses the immediate child supports.

    Scoring order:
        ``fit_score_partial(X)`` scores before learning, following PySAD's
        prequential convention. For the paper's learn-then-score order, call
        ``fit_partial(X)`` followed by ``score_partial(X)``. Both orders leave
        scoring itself free of updates. An unfitted forest returns 0.0; the
        original reference cannot score an unfitted forest. A tree without any
        selected points contributes zero depth instead of raising an error.

    Subsampling correction:
        The reference independently resamples expired points, which can remove
        observations a tree never learned and corrupt its count. This version
        stores each point's original per-tree selection and uses it when the
        point expires. It retains the reference's forgetting RNG draw for draw
        order consistency. Scores can therefore differ from the reference after
        expiration when ``subsample < 1``. With ``subsample=1``, trained scores
        follow the reference's single-point updates up to floating-point rounding.

    Input ownership:
        Every fitted point is copied into a separate float64 array. The model
        owns that copy until it expires, so callers may overwrite or reuse their
        input buffers without changing the history used for forgetting. The
        original reference may retain array views into caller-owned data, so
        later mutations can change what it forgets. With subsampling, the window
        also retains the point's original selection flags until expiration.

    Batch behavior:
        Inherited ``fit`` and ``fit_score`` apply one update per row. The
        reference's ``learn_batch`` processes the supplied rows together before
        expiring old rows, so one bulk update can build different trees from
        repeated single-point updates. Numerical reference parity is restricted
        to one-point batches, not arbitrary bulk batches or the paper's batched
        experiments. Parallel batch execution is not exposed. ``window_size``
        must be finite and positive; the reference's unbounded-window mode is
        not supported. Memory and per-instance work stay bounded as the stream grows.

    ``random_state`` controls one shared NumPy ``RandomState``. None uses NumPy's
    global state, as in the original reference. Unlike CapyMOA, this model does
    not create independent generators for each tree.

    Args:
        num_trees (int): Number of trees (Default=100, as in the reference code).
        max_leaf_samples (int): Base split threshold (Default=32).
        window_size (int): Number of recent instances retained for forgetting
            (Default=2048).
        growth_criterion (str): 'adaptive' doubles the split threshold per depth;
            'fixed' keeps it constant. Corresponds to the reference's ``type``
            parameter (Default='adaptive').
        subsample (float): Probability of including a point in each tree, in
            (0, 1] (Default=1.0).
        branching_factor (int): Number of children per split, at least two
            (Default=2).
        split (str): Splitting strategy. Only 'axisparallel' is supported, as for
            the reference's ``metric`` parameter (Default='axisparallel').
        random_state (int, np.random.RandomState, or None): Seed or random number
            generator. None draws from NumPy's global random state (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import OnlineIsolationForest
        >>> rng = np.random.default_rng(0)
        >>> model = OnlineIsolationForest(num_trees=10, max_leaf_samples=4, window_size=32, random_state=0)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(40, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        num_trees: int = 100,
        max_leaf_samples: int = 32,
        window_size: int = 2048,
        growth_criterion: str = "adaptive",
        subsample: float = 1.0,
        branching_factor: int = 2,
        split: str = "axisparallel",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        if num_trees < 1:
            raise ValueError("num_trees must be positive.")
        if max_leaf_samples < 1:
            raise ValueError("max_leaf_samples must be positive.")
        if window_size < 1:
            raise ValueError("window_size must be positive.")
        if growth_criterion not in {"adaptive", "fixed"}:
            raise ValueError("growth_criterion must be 'adaptive' or 'fixed'.")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1].")
        if branching_factor < 2:
            raise ValueError("branching_factor must be at least two.")
        if split != "axisparallel":
            raise ValueError("split must be 'axisparallel'.")

        self.num_trees = num_trees
        self.max_leaf_samples = max_leaf_samples
        self.window_size = window_size
        self.growth_criterion = growth_criterion
        self.subsample = subsample
        self.branching_factor = branching_factor
        self.split = split
        self.random_state = random_state
        self.rng_ = check_random_state(random_state)
        self._inv_log = 1.0 / math.log(2 * branching_factor)
        self.normalization_ = 0.0
        self.trees_ = [
            _OnlineIsolationTree(
                max_leaf_samples=max_leaf_samples,
                growth_criterion=growth_criterion,
                subsample=subsample,
                branching_factor=branching_factor,
            )
            for _ in range(num_trees)
        ]
        self.window_: deque[tuple[NDArray[Any], NDArray[Any] | None]] = deque()

        # Packed 2D arrays across trees for fast vectorized binary-tree scoring.
        cap = 16
        self._tree_idx = np.arange(num_trees, dtype=np.intp)
        self._p_cap = cap
        self._p_dim = np.zeros((num_trees, cap), dtype=np.intp)
        self._p_split = np.zeros((num_trees, cap), dtype=np.float64)
        self._p_left = np.zeros((num_trees, cap), dtype=np.intp)
        self._p_right = np.zeros((num_trees, cap), dtype=np.intp)
        self._p_leaf_pl = np.zeros((num_trees, cap), dtype=np.float64)
        self._p_max_depth = 0
        self._rust_engine = (
            _kernels.OnlineIsolationForestEngine(
                num_trees=int(num_trees),
                max_leaf_samples=int(max_leaf_samples),
                window_size=int(window_size),
                growth_criterion=str(growth_criterion),
                subsample=float(subsample),
                branching_factor=int(branching_factor),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.OnlineIsolationForestEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self.rng_ is np.random.mtrand._rand:
            state["rng_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.rng_ = check_random_state(self.rng_)

    def _ensure_packed_cap(self, needed: int) -> None:
        if needed <= self._p_cap:
            return
        new_cap = self._p_cap
        while new_cap < needed:
            new_cap *= 2
        n_trees = self.num_trees
        old_cap = self._p_cap
        for attr in ("_p_dim", "_p_left", "_p_right"):
            old = getattr(self, attr)
            arr = np.zeros((n_trees, new_cap), dtype=np.intp)
            arr[:, :old_cap] = old
            setattr(self, attr, arr)
        for attr in ("_p_split", "_p_leaf_pl"):
            old = getattr(self, attr)
            arr = np.zeros((n_trees, new_cap), dtype=np.float64)
            arr[:, :old_cap] = old
            setattr(self, attr, arr)
        self._p_cap = new_cap

    def _pack_tree(self, t_idx: int) -> None:
        tree = self.trees_[t_idx]
        root = tree.root
        if root is None:
            tree.max_depth = 0
            tree.node_count = 0
            self._p_dim[t_idx, 0] = 0
            self._p_split[t_idx, 0] = 0.0
            self._p_left[t_idx, 0] = 0
            self._p_right[t_idx, 0] = 0
            self._p_leaf_pl[t_idx, 0] = 0.0
            return

        # Collect nodes in BFS/DFS order to assign slots.
        nodes: list[_OnlineIsolationNode] = []
        stack = [root]
        max_d = 0
        while stack:
            u = stack.pop()
            u.slot = len(nodes)
            nodes.append(u)
            if u.depth > max_d:
                max_d = u.depth
            if u.children is not None:
                stack.append(u.children[1])
                stack.append(u.children[0])

        nc = len(nodes)
        tree.max_depth = max_d
        tree.node_count = nc
        self._ensure_packed_cap(nc)

        p_dim = self._p_dim[t_idx]
        p_split = self._p_split[t_idx]
        p_left = self._p_left[t_idx]
        p_right = self._p_right[t_idx]
        p_leaf_pl = self._p_leaf_pl[t_idx]
        mls = self.max_leaf_samples
        inv_log = self._inv_log

        for u in nodes:
            s = u.slot
            if u.children is None:
                p_dim[s] = 0
                p_split[s] = 0.0
                p_left[s] = s
                p_right[s] = s
                ns = u.data_size
                p_leaf_pl[s] = u.depth + (0.0 if ns <= mls else math.log(ns / mls) * inv_log)
            else:
                p_dim[s] = u.dim
                p_split[s] = u.split_val
                p_left[s] = u.children[0].slot
                p_right[s] = u.children[1].slot
                p_leaf_pl[s] = 0.0

    def _update_packed_leaf(self, tree_index: int, changed: bool, leaf: Any) -> bool:
        """Sync packed arrays for one tree after learn_one/unlearn_one and return whether repacked."""
        if changed:
            self._pack_tree(tree_index)
            return True
        if leaf is not None:
            ns = leaf.data_size
            mls = self.max_leaf_samples
            self._p_leaf_pl[tree_index, leaf.slot] = leaf.depth + (
                0.0 if ns <= mls else math.log(ns / mls) * self._inv_log
            )
        return False

    def _unlearn_oldest(self) -> bool:
        """Evict and unlearn the oldest window instance and return whether any tree was repacked."""
        old_x, old_selected = self.window_.popleft()
        binary = self.branching_factor == 2
        any_repacked = False
        for i, tree in enumerate(self.trees_):
            was_sel = bool(old_selected[i]) if old_selected is not None else True
            changed, leaf = tree.unlearn_one(
                X=old_x,
                rng=self.rng_,
                selected=was_sel,
            )
            if binary and was_sel and self._update_packed_leaf(i, changed, leaf):
                any_repacked = True
        return any_repacked

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> OnlineIsolationForest:
        """Learns one instance, then forgets the oldest if the window is full.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to learn.
            y (int or None): Ignored (Default=None).

        Returns:
            OnlineIsolationForest: self.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            if not self._rng_synced:
                self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(None))
                self._rng_synced = True
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            return self
        x = np.array(X, dtype=np.float64, copy=True)
        selected = np.empty(self.num_trees, dtype=bool) if self.subsample < 1.0 else None
        binary = self.branching_factor == 2
        any_repacked = False

        for i, tree in enumerate(self.trees_):
            learned, changed, leaf = tree.learn_one(x, self.rng_)
            if selected is not None:
                selected[i] = learned
            if binary and learned and self._update_packed_leaf(i, changed, leaf):
                any_repacked = True

        self.window_.append((x, selected))
        if len(self.window_) > self.window_size and self._unlearn_oldest():
            any_repacked = True

        if any_repacked:
            self._p_max_depth = max(t.max_depth for t in self.trees_)

        self.normalization_ = _path_length(
            num_samples=len(self.window_) * self.subsample,
            max_leaf_samples=self.max_leaf_samples,
            inv_log=self._inv_log,
        )
        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores an instance without learning it.

        Args:
            X (np.float64 array of shape (num_features,)): Instance to score.

        Returns:
            float: Anomaly score in [0, 1], or 0.0 before learning. Higher scores
                represent more anomalous instances.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
        if not self.window_:
            return 0.0
        if self.branching_factor == 2:
            x = np.asarray(X, dtype=np.float64)
            max_d = self._p_max_depth
            if max_d == 0:
                depth = float(self._p_leaf_pl[:, 0].sum()) / self.num_trees
            else:
                nodes = np.where(
                    x[self._p_dim[:, 0]] >= self._p_split[:, 0],
                    self._p_right[:, 0],
                    self._p_left[:, 0],
                )
                t_idx = self._tree_idx
                p_dim = self._p_dim
                p_split = self._p_split
                p_left = self._p_left
                p_right = self._p_right
                for _ in range(max_d - 1):
                    nodes = np.where(
                        x[p_dim[t_idx, nodes]] >= p_split[t_idx, nodes],
                        p_right[t_idx, nodes],
                        p_left[t_idx, nodes],
                    )
                depth = float(self._p_leaf_pl[t_idx, nodes].sum()) / self.num_trees
            return float(2.0 ** (-depth / (self.normalization_ + np.finfo(float).eps)))

        depth = sum(tree.predict_one(X) for tree in self.trees_) / self.num_trees
        return float(2.0 ** (-depth / (self.normalization_ + np.finfo(float).eps)))

    def _tree_left_fractions(self, tree_idx: int, node_count: int) -> NDArray[np.float64]:
        """Compute empirical left-child cover fractions at each node of one packed tree."""
        left_fractions = np.full(node_count, 0.5, dtype=np.float64)
        root = self.trees_[tree_idx].root
        if root is None:
            return left_fractions

        stack = [root]
        while stack:
            node = stack.pop()
            if node.children is None:
                continue
            left_child, right_child = node.children
            total = left_child.data_size + right_child.data_size
            if total > 0:
                left_fractions[node.slot] = left_child.data_size / total
            stack.append(right_child)
            stack.append(left_child)
        return left_fractions

    def _packed_tree_for_shap(
        self, tree_idx: int
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Extract packed tree arrays and cover fractions formatted for TreeSHAP."""
        tree = self.trees_[tree_idx]
        if tree.max_depth == 0:
            return (
                np.array([-1], dtype=np.intp),
                np.array([0.0], dtype=np.float64),
                np.array([0], dtype=np.intp),
                np.array([0], dtype=np.intp),
                np.array([0.0], dtype=np.float64),
                np.array([0.5], dtype=np.float64),
            )

        nc = tree.node_count
        p_left = self._p_left[tree_idx, :nc]
        p_right = self._p_right[tree_idx, :nc]
        features = self._p_dim[tree_idx, :nc].copy()
        features[p_left == p_right] = -1
        return (
            features,
            self._p_split[tree_idx, :nc],
            p_left,
            p_right,
            self._p_leaf_pl[tree_idx, :nc],
            self._tree_left_fractions(tree_idx, nc),
        )

    def explain_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Returns per-feature SHAP values for the anomaly score of the next instance.

        Uses the TreeSHAP algorithm :cite:`lundberg2020consistent` to compute exact SHAP values
        for the tree ensemble. The SHAP values explain the average path length (depth) across
        trees, which is monotonically related to the anomaly score. Positive values indicate
        features that increase the path length (making the instance more normal), negative values
        indicate features that decrease the path length (making the instance more anomalous).

        Like ``score_partial``, it does not update the model or record the instance. Before
        the first instance is fitted, the method returns zeros of shape ``(num_features,)``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to explain.

        Returns:
            np.float64 array of shape (num_features,): SHAP values, one per feature.
            Positive values mean the feature increases the average path length (more normal),
            negative values mean it decreases the path length (more anomalous).
            Returns zeros before any fitting.

        Raises:
            ValueError: If `X` holds NaN.
        """
        x = np.asarray(X)
        if x.dtype.kind in "fc" and bool(np.isnan(x).any()):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        if self._rust_engine is not None and not _kernels._verify_active:
            return np.asarray(
                self._rust_engine.explain_partial(_kernels.as_1d_f64(x)),
                dtype=np.float64,
            )

        if not self.window_ or self.branching_factor != 2:
            # TreeSHAP currently only supports binary trees.
            return np.zeros(x.shape[0], dtype=np.float64)

        num_features = x.shape[0]
        extracted = [self._packed_tree_for_shap(t_idx) for t_idx in range(self.num_trees)]
        trees_features, trees_thresholds, trees_left, trees_right, trees_values, trees_fracs = zip(
            *extracted, strict=True
        )
        return treeshap_ensemble(
            x,
            trees_features,
            trees_thresholds,
            trees_left,
            trees_right,
            trees_values,
            num_features,
            trees_left_fractions=trees_fracs,
        )

    def score_explain_partial(self, X: NDArray[Any]) -> tuple[float, NDArray[np.float64]]:
        """Returns the anomaly score and per-feature TreeSHAP attributions for the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and explain.

        Returns:
            tuple: ``(score, shap_values)`` where ``score`` matches ``score_partial`` and
            ``shap_values`` matches ``explain_partial``.

        Raises:
            ValueError: If `X` holds NaN.
        """
        return self._score_and_explain_partial(
            np.asarray(X, dtype=np.float64), self.explain_partial
        )

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            if not self._rng_synced:
                self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(None))
                self._rng_synced = True
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if not self._rng_synced:
                self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(None))
                self._rng_synced = True
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
