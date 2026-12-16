from __future__ import annotations

import numbers
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.explainability import treeshap_ensemble
from pysad.utils.validation import check_feature_bounds


class HalfSpaceTrees(BaseModel):
    """Scores each instance by how few instances of the previous window fall into the same nodes of random half-space trees :cite:`tan2011fast`.

    Instances are scored against the reference mass profile built from the previous window before being recorded into the next one (Algorithm 3). Algorithm 3 does not score the first window: its first `window_size` instances only build the initial reference profile. pysad does score them, which departs from the paper (and from river and scikit-multiflow, which return a constant during the first window): each first-window instance that `initial_window_X` does not cover is scored against the partial profile of the n instances recorded before it in that window (without its own mass), and that score is rescaled by `window_size / n`, which estimates the mass a full window would hold, so that first-window scores are on the same scale as later ones. The very first instance of a stream without `initial_window_X` has n = 0 and scores 0.0. From the instance after the first window on, scoring follows Algorithm 3. As in the paper, each tree splits its own random work space by default: for every feature, a point s is drawn uniformly from [min, max] and the tree covers s ± 2 * max(s - min, max - s), so trees differ even on 1-D streams. The paper scores `r * 2^k` at the terminal node only (the node at maximum depth or the first one on the path holding at most sizeLimit instances), whereas pysad sums `r * 2^k` over every node on the path, with no sizeLimit early stop. The sum uses the mass of every level, and on 17 ODDS datasets it gave a higher AUROC than the terminal-node score on 16 of them. Each tree is a full binary tree of depth `max_depth`, kept in NumPy arrays: a split feature and a float64 split value for each of its 2^max_depth - 1 internal nodes, and two masses for each of its 2^(max_depth + 1) - 1 nodes, in the smallest unsigned integer type that holds `window_size`. With the defaults, the 25 trees take about 11 MB. A point is routed down every tree in one vectorized pass: each tree's current node is kept as one heap index, and each depth step reads the splits and advances that index for all trees at once, so no Python loop iterates over trees.

    :meth:`explain_partial` returns the per-feature attribution weights of one instance.
    Each tree routes the instance down one path from its root to a leaf. The tree blames the
    feature of the rarest node on that path that has a split. This is the internal node that
    holds the fewest reference instances. A leaf has no split feature, so it is never blamed. A
    rare node marks an anomalous region. The tree gives that feature a weight of two raised to
    the node's depth, divided by one more than the mass of the node. When several nodes hold the
    same mass, the shallowest one is used. The weights of all trees are normalized to sum to one.
    A larger weight means that more of the blame falls on that feature. The weights have shape
    ``(num_features,)``. Before the first instance is fitted all masses are zero, so the method
    returns zeros of shape ``(num_features,)``.
    This attribution scheme is an addition of pysad. It is not part of the cited paper.
    Both :meth:`explain_partial` and :meth:`score_partial` raise a ``ValueError`` for an
    instance with NaN.

    Args:
        feature_mins (np.float64 array of shape (num_features,)): Minimum boundary of the features. Together with `feature_maxes` it sets the resolution of the grid that the trees split the feature space into: each feature is divided into cells between these bounds. A range much narrower than the data can make normal points look rare and push scores worse than random. Values outside the range fall into the outermost cells of each tree's work space (see the production guide: https://pysad.readthedocs.io/en/stable/guides/production.html). Integer arrays are converted to float.
        feature_maxes (np.float64 array of shape (num_features,)): Maximum boundary of the features, at least `feature_mins`. Together with `feature_mins` it sets the resolution of the grid that the trees split the feature space into: each feature is divided into cells between these bounds. A range much narrower than the data can make normal points look rare and push scores worse than random. Values outside the range fall into the outermost cells of each tree's work space (see the production guide: https://pysad.readthedocs.io/en/stable/guides/production.html). Integer arrays are converted to float.
        window_size (int): The size of the window. Must be a positive integer (Default=250, as in the paper).
        num_trees (int): The number of trees. Must be a positive integer (Default=25).
        max_depth (int): Maximum depth of the trees. Must be a positive integer (Default=15).
        initial_window_X (np.float64 array of shape (num_initial_instances,num_features)): The initial window to fit for initial calibration period. As in Algorithm 3 of :cite:`tan2011fast`, it holds the first `window_size` instances of the stream. The model fits them to build the reference mass profile and does not score them (Default=None).
        random_work_space (bool): Whether each tree splits its own random work space, as in the paper. If False, every tree splits [feature_mins, feature_maxes], so on 1-D streams all trees are identical (Default=True).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the work spaces and split features of the trees. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).

    Raises:
        ValueError: If `window_size`, `num_trees` or `max_depth` is not a positive integer, if `random_work_space` is not a bool, or if `feature_mins` and `feature_maxes` are not finite 1-D arrays of the same length with every minimum at most its maximum.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import HalfSpaceTrees
        >>> rng = np.random.default_rng(0)
        >>> model = HalfSpaceTrees(feature_mins=[0.0, 0.0], feature_maxes=[1.0, 1.0], window_size=25, num_trees=10, max_depth=5, random_state=0)
        >>> _ = model.fit_score(rng.uniform(0.0, 0.2, size=(50, 2)))
        >>> model.score_partial(np.array([0.9, 0.9])) > model.score_partial(np.array([0.1, 0.1]))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        feature_mins: NDArray[np.float64] | list[float] | tuple[float, ...],
        feature_maxes: NDArray[np.float64] | list[float] | tuple[float, ...],
        window_size: int = 250,
        num_trees: int = 25,
        max_depth: int = 15,
        initial_window_X: NDArray[np.float64] | None = None,
        random_work_space: bool = True,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        for name, value in [
            ("window_size", window_size),
            ("num_trees", num_trees),
            ("max_depth", max_depth),
        ]:
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

        if not isinstance(random_work_space, bool | np.bool_):
            raise ValueError(f"random_work_space must be a bool, got {random_work_space!r}.")

        self.feature_mins, self.feature_maxes = check_feature_bounds(feature_mins, feature_maxes)

        self.window_size = int(window_size)
        self.max_depth = int(max_depth)
        self.num_trees = int(num_trees)
        self.random_work_space = bool(random_work_space)
        self.random_state = random_state

        self.num_dimensions = len(self.feature_maxes)

        # Full binary trees in heap order: node i has the children 2i + 1 and 2i + 2, so a node needs
        # no pointers, and only the 2^max_depth - 1 internal nodes hold a split. The feature indices and
        # the masses take the smallest unsigned integers that hold them: a node records at most
        # `window_size` instances per window.
        num_splits = 2**self.max_depth - 1
        self._num_nodes = 2 * num_splits + 1
        self._mass_dtype = np.min_scalar_type(self.window_size)
        self.split_atts: NDArray[Any] = np.empty(
            (self.num_trees, num_splits), dtype=np.min_scalar_type(self.num_dimensions - 1)
        )
        self.split_values: NDArray[np.float64] = np.empty((self.num_trees, num_splits))
        rng = check_random_state(random_state)
        for tree in range(self.num_trees):
            self.split_atts[tree], self.split_values[tree] = self._build_tree(rng)
        self._py_l_mass: NDArray[Any] | None = None
        self._py_r_mass: NDArray[Any] | None = None
        # r * 2^k of a node at depth k.
        self._depth_weights: NDArray[np.int64] = 2 ** np.arange(self.max_depth + 1, dtype=np.int64)
        # Traversal state shared by every point. Each tree's current node is kept as the
        # tree-independent heap index u = node + 1, one per row of `self._flat_path`, so a depth
        # step is u <- 2u + goes_right for every tree at once and no Python loop touches a single
        # tree. The split and the mass arrays are read as one flat array in which node n of tree t
        # sits at t * num_splits + n and t * num_nodes + n: gathering a split needs the index
        # u + t * num_splits - 1, a mass cell u + t * num_nodes - 1.
        self._split_shift: NDArray[np.intp] = (
            np.arange(self.num_trees, dtype=np.intp) * num_splits - 1
        )
        self._mass_shift: NDArray[np.intp] = (
            np.arange(self.num_trees, dtype=np.intp) * self._num_nodes - 1
        )
        self._flat_path: NDArray[np.intp] = np.empty(
            (self.max_depth + 1, self.num_trees), dtype=np.intp
        )
        self._idx_buf: NDArray[np.intp] = np.empty(self.num_trees, dtype=np.intp)
        self._att_buf: NDArray[Any] = np.empty(self.num_trees, dtype=self.split_atts.dtype)
        self._val_buf: NDArray[np.float64] = np.empty(self.num_trees)
        self._x_buf: NDArray[np.float64] = np.empty(self.num_trees)
        self._goes_right_buf: NDArray[np.bool_] = np.empty(self.num_trees, dtype=np.bool_)
        self._split_atts_u16: NDArray[np.uint16] | None = None

        self._py_is_first_window = True
        self._py_step = 0
        self._rust_engine = (
            _kernels.HalfSpaceTreesEngine(
                feature_mins=self.feature_mins,
                feature_maxes=self.feature_maxes,
                num_trees=self.num_trees,
                max_depth=self.max_depth,
                window_size=self.window_size,
                seed=0,
                split_atts=self.split_atts.astype(np.uint16, copy=False),
                split_values=self.split_values,
            )
            if (
                self.num_dimensions <= 65536
                and _kernels.should_use_rust(None, _kernels.HalfSpaceTreesEngine)
                and _kernels.half_space_trees_path is _kernels._ORIG_HALF_SPACE_TREES_PATH
            )
            else None
        )
        if self._rust_engine is None or _kernels._verify_active:
            self._ensure_py_masses()
        if initial_window_X is not None:
            self.fit(initial_window_X)

    def _ensure_py_masses(self) -> tuple[NDArray[Any], NDArray[Any]]:
        if self._py_l_mass is None or self._py_r_mass is None:
            self._py_l_mass = np.zeros((self.num_trees, self._num_nodes), dtype=self._mass_dtype)
            self._py_r_mass = np.zeros_like(self._py_l_mass)
        return self._py_l_mass, self._py_r_mass

    @property
    def step(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.step)
        return self._py_step

    @step.setter
    def step(self, value: int) -> None:
        self._py_step = int(value)

    @property
    def is_first_window(self) -> bool:
        if self._rust_engine is not None and not _kernels._verify_active:
            return bool(self._rust_engine.is_first_window)
        return self._py_is_first_window

    @is_first_window.setter
    def is_first_window(self, value: bool) -> None:
        self._py_is_first_window = bool(value)

    @property
    def l_mass(self) -> NDArray[Any]:
        if self._rust_engine is not None and not _kernels._verify_active:
            return np.asarray(self._rust_engine.l_mass(), dtype=self._mass_dtype).reshape(
                self.num_trees, self._num_nodes
            )
        return self._ensure_py_masses()[0]

    @property
    def r_mass(self) -> NDArray[Any]:
        if self._rust_engine is not None and not _kernels._verify_active:
            return np.asarray(self._rust_engine.r_mass(), dtype=self._mass_dtype).reshape(
                self.num_trees, self._num_nodes
            )
        return self._ensure_py_masses()[1]

    def _sync_from_rust(self) -> None:
        if self._rust_engine is None:
            return
        self._py_step = int(self._rust_engine.step)
        self._py_is_first_window = bool(self._rust_engine.is_first_window)
        self._py_l_mass = np.asarray(self._rust_engine.l_mass(), dtype=self._mass_dtype).reshape(
            self.num_trees, self._num_nodes
        )
        self._py_r_mass = np.asarray(self._rust_engine.r_mass(), dtype=self._mass_dtype).reshape(
            self.num_trees, self._num_nodes
        )

    def _work_space(
        self, rng: np.random.RandomState
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if not self.random_work_space:
            return self.feature_mins.copy(), self.feature_maxes.copy()

        # Tan et al. (IJCAI 2011), Section 3.1: s ~ U(min, max), work range s ± 2 * max(s - min, max - s).
        s = rng.uniform(self.feature_mins, self.feature_maxes)
        half_width = 2.0 * np.maximum(s - self.feature_mins, self.feature_maxes - s)

        return s - half_width, s + half_width

    def _build_tree(self, rng: np.random.RandomState) -> tuple[NDArray[Any], NDArray[np.float64]]:
        """Draws the split features and computes the split values of one tree, in heap order.

        The tree halves its work space at every internal node: the node splits the feature drawn for it at the
        middle of the node's range. The features are drawn in depth-first order (a node, then its left subtree,
        then its right subtree), as a recursive build would draw them.
        """
        mins, maxes = self._work_space(rng)
        depth = self.max_depth
        atts_depth_first = rng.randint(self.num_dimensions, size=2**depth - 1)

        # Position in depth-first order of every internal node, level by level in heap order. The right child
        # of a node at depth k comes after the 2^(depth - k - 1) - 1 internal nodes of its left subtree.
        level = np.zeros(1, dtype=np.intp)
        levels = [level]
        for k in range(depth - 1):
            level = np.stack([level + 1, level + 2 ** (depth - k - 1)], axis=1).ravel()
            levels.append(level)
        atts = atts_depth_first[np.concatenate(levels)]

        # The range of feature q at a node is set by its nearest ancestor that also splits q (the upper bound
        # if the path goes left there, the lower bound if it goes right), or by the work space if none does.
        values = np.empty(2**depth - 1)
        for k in range(depth):
            nodes = np.arange(2**k - 1, 2 ** (k + 1) - 1)
            q = atts[nodes]
            lower, upper = mins[q], maxes[q]
            for ancestor_depth in range(k):  # from the root down, so that the nearest ancestor wins
                ancestors = ((nodes + 1) >> (k - ancestor_depth)) - 1
                goes_right = (((nodes + 1) >> (k - ancestor_depth - 1)) & 1) == 1
                splits_q = atts[ancestors] == q
                upper = np.where(splits_q & ~goes_right, values[ancestors], upper)
                lower = np.where(splits_q & goes_right, values[ancestors], lower)
            values[nodes] = (upper + lower) / 2.0

        return atts, values

    def _path(self, X: NDArray[np.float64]) -> NDArray[np.intp]:
        """Returns the flat index into the mass arrays of the max_depth + 1 nodes that `X` visits in each tree."""
        rust_path = _kernels.half_space_trees_path
        if (
            rust_path is not None
            and (
                _kernels.get_backend() != "python"
                or rust_path is not _kernels._ORIG_HALF_SPACE_TREES_PATH
            )
            and self.num_dimensions <= 65536
        ):
            x = np.asarray(X, dtype=np.float64)
            if x.ndim == 1 and x.shape[0] >= self.num_dimensions:
                split_atts_u16 = self._split_atts_u16
                if split_atts_u16 is None:
                    split_atts_u16 = self.split_atts.astype(np.uint16, copy=False)
                    self._split_atts_u16 = split_atts_u16
                return np.asarray(
                    rust_path(x, split_atts_u16, self.split_values, self.max_depth),
                    dtype=np.intp,
                )

        return self._path_numpy(X)

    def _path_numpy(self, X: NDArray[np.float64]) -> NDArray[np.intp]:
        X = np.asarray(X)
        # A float64 X can be gathered through a reusable buffer; other dtypes (a float32 or an int
        # point, for example) would not cast into it, so they take the allocating path.
        x_buf: Any = self._x_buf if X.dtype == np.float64 else None
        path = self._flat_path
        path[0] = 1  # every tree starts at its root, whose heap index is u = node + 1 = 1
        att_buf, val_buf, goes_right, idx = (
            self._att_buf,
            self._val_buf,
            self._goes_right_buf,
            self._idx_buf,
        )
        split_atts, split_values = self.split_atts.reshape(-1), self.split_values.reshape(-1)
        for k in range(self.max_depth):
            u, next_u = path[k], path[k + 1]
            np.add(u, self._split_shift, out=idx)
            x_vals = X.take(split_atts.take(idx, out=att_buf), out=x_buf)
            np.greater(x_vals, split_values.take(idx, out=val_buf), out=goes_right)
            np.add(u, u, out=next_u)
            np.add(next_u, goes_right, out=next_u)

        # The path holds heap indices; add the per-tree base to turn them into mass cell indices.
        np.add(path, self._mass_shift, out=path)

        return path

    def _fit_path(self, path: NDArray[np.intp]) -> None:
        l_mass, r_mass = self._ensure_py_masses()
        self._py_step += 1
        l_mass.reshape(-1)[path] += 1

        if self._py_step % self.window_size == 0:
            # Update model: r <- l and l <- 0 on every node.
            self._py_r_mass, self._py_l_mass = l_mass, r_mass
            self._py_l_mass.fill(0)
            self._py_is_first_window = False

    def _score_path(self, path: NDArray[np.intp]) -> float:
        # During the first window there is no reference yet, so score against the mass recorded so far.
        l_mass, r_mass = self._ensure_py_masses()
        mass = (l_mass if self._py_is_first_window else r_mass).reshape(-1)[path]
        s = float((mass * self._depth_weights[:, None]).sum())

        if self._py_is_first_window and self._py_step > 0:
            # Not in the paper: scale the partial profile of the `step` instances recorded so far
            # up to a full window, so first-window scores match the scale of later ones.
            s *= self.window_size / self._py_step

        return 0.0 - s

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> HalfSpaceTrees:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            return self
        self._fit_path(self._path(X))

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance against the reference mass profile built from the previous window, without recording it.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance. During the first window there is no previous window to score against, and Algorithm 3 does not score these instances. pysad scores them against the partial profile of the n instances recorded so far in that window, rescaled by `window_size / n` to the scale of a full window (0.0 when nothing has been recorded yet). This rescaling is pysad's own and is not part of the paper.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
        return self._score_path(self._path(X))

    def explain_partial(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Returns per-feature attribution weights for the anomaly score of the next instance.

        Each tree routes the instance down one path from its root to a leaf. The tree blames the
        feature of the rarest node on that path that has a split. This is the internal node that
        holds the fewest reference instances. A leaf has no split feature, so it is never blamed.
        The tree gives that feature a weight of two raised to the node's depth, divided by one
        more than the mass of the node. When several nodes hold the same mass, the shallowest one
        is used. The weights of all trees are normalized to sum to one, so a larger weight means
        that more of the blame falls on that feature.

        Like ``score_partial``, it does not update the model or record the instance. Before the
        first instance is fitted all masses are zero, so it returns zeros of shape
        ``(num_features,)``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to explain.

        Returns:
            np.float64 array of shape (num_features,): Non-negative attribution weights, one per
            feature, summing to one (zeros when nothing has been fitted yet).

        Raises:
            ValueError: If `X` holds NaN.
        """
        x = np.asarray(X)
        if x.dtype.kind in "fc" and bool(np.isnan(x).any()):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        if self.step == 0:  # nothing fitted yet: no mass to attribute
            return np.zeros(self.num_dimensions, dtype=np.float64)

        self._sync_from_rust()
        path = self._path(x)  # mass cell indices, shape (max_depth + 1, num_trees)
        num_trees = self.num_trees
        num_splits = 2**self.max_depth - 1

        # Mass of every internal node on every tree's path, shape (max_depth, num_trees).
        mass_buf = self._py_l_mass if self._py_is_first_window else self._py_r_mass
        assert mass_buf is not None
        mass = mass_buf.reshape(-1)[path][: self.max_depth].astype(np.float64)

        # Each tree blames the feature it splits on at its rarest internal node (fewest reference
        # instances), weighted by two raised to that node's depth. A rare node indicates an
        # anomalous region. A leaf has no split, so it is never blamed.
        depth_weight = self._depth_weights[: self.max_depth, None]
        rarity = depth_weight / (mass + 1.0)  # (max_depth, num_trees)
        best_depth = np.argmin(mass, axis=0)  # (num_trees,) depth of the rarest node per tree
        tree_id = np.arange(num_trees, dtype=np.intp)
        rarity_weight = rarity[best_depth, tree_id]  # (num_trees,)

        # Split feature of the rarest node on every tree's path, as a flat index into split_atts.
        # Node n of tree t sits at t * num_splits + n, and n = path - t * num_nodes,
        # so the flat index is path - t * (num_splits + 1).
        best_node = path[best_depth, tree_id]
        flat_split_index = best_node - tree_id * (num_splits + 1)
        split_feature = self.split_atts.reshape(-1)[flat_split_index]  # (num_trees,)

        attribution = np.bincount(
            split_feature,
            weights=rarity_weight,
            minlength=self.num_dimensions,
        ).astype(np.float64)

        total = float(attribution.sum())
        if total > 0.0:
            attribution = attribution / total

        return attribution

    def _treeshap_structure(
        self,
    ) -> tuple[
        list[NDArray[np.intp]],
        list[NDArray[np.float64]],
        list[NDArray[np.intp]],
        list[NDArray[np.intp]],
        list[NDArray[np.float64]],
        list[NDArray[np.float64]],
    ]:
        """Extract tree structure and leaf values for TreeSHAP.

        Returns:
            Tuple of (trees_features, trees_thresholds, trees_left, trees_right,
            trees_values, trees_left_fractions) for treeshap_ensemble.
        """
        num_splits = 2**self.max_depth - 1
        num_nodes = 2 * num_splits + 1
        mass_buf = self._py_l_mass if self._py_is_first_window else self._py_r_mass
        if mass_buf is None:
            l_m, r_m = self._ensure_py_masses()
            mass_buf = l_m if self._py_is_first_window else r_m
        mass = mass_buf.reshape(-1).astype(np.float64)

        trees_features: list[NDArray[np.intp]] = []
        trees_thresholds: list[NDArray[np.float64]] = []
        trees_left: list[NDArray[np.intp]] = []
        trees_right: list[NDArray[np.intp]] = []
        trees_values: list[NDArray[np.float64]] = []
        trees_left_fractions: list[NDArray[np.float64]] = []

        for tree in range(self.num_trees):
            # Node indices for this tree in the flat mass array
            base = tree * num_nodes

            # Features: split feature for internal nodes, -1 for leaves
            features = np.full(num_nodes, -1, dtype=np.intp)
            features[:num_splits] = self.split_atts[tree]

            # Thresholds: split value for internal nodes, 0 for leaves
            thresholds = np.zeros(num_nodes, dtype=np.float64)
            thresholds[:num_splits] = self.split_values[tree]

            # Children in heap order: node i has children 2i+1, 2i+2
            left = np.full(num_nodes, -1, dtype=np.intp)
            right = np.full(num_nodes, -1, dtype=np.intp)
            for i in range(num_splits):
                left[i] = 2 * i + 1
                right[i] = 2 * i + 2

            # Leaf values: negative cumulative mass * depth_weight along path to each leaf.
            # The anomaly score contribution of a tree is -sum(mass * 2^depth) along the path.
            # TreeSHAP explains the leaf value, so we use the negative sum to make
            # positive SHAP values correspond to increased anomaly score (more anomalous).
            depth = np.zeros(num_nodes, dtype=np.intp)
            for i in range(1, num_nodes):
                depth[i] = depth[(i - 1) // 2] + 1

            values = np.zeros(num_nodes, dtype=np.float64)
            for i in range(num_nodes):
                contrib = mass[base + i] * (2 ** depth[i])
                if i == 0:
                    values[i] = -contrib
                else:
                    parent = (i - 1) // 2
                    values[i] = values[parent] - contrib

            trees_features.append(features)
            trees_thresholds.append(thresholds)
            trees_left.append(left)
            trees_right.append(right)
            trees_values.append(values)

            # Left fractions: default 0.5 for all internal nodes
            left_fracs = np.full(num_nodes, 0.5, dtype=np.float64)
            trees_left_fractions.append(left_fracs)

        return (
            trees_features,
            trees_thresholds,
            trees_left,
            trees_right,
            trees_values,
            trees_left_fractions,
        )

    def score_explain_partial(self, X: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        """Returns the anomaly score and per-feature SHAP values for the next instance.

        Uses the TreeSHAP algorithm :cite:`lundberg2020consistent` to compute exact SHAP values
        for the tree ensemble. The SHAP values explain the anomaly score contribution of each
        tree (negative sum of mass * 2^depth along the path), averaged across trees.
        Positive SHAP values indicate features that increase the anomaly score (more anomalous),
        negative values indicate features that decrease the anomaly score (more normal).

        Like ``score_partial``, it does not update the model or record the instance. Before
        the first instance is fitted, the method returns 0.0 and zeros of shape
        ``(num_features,)``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and explain.

        Returns:
            tuple: (score, shap_values) where
                score (float): The anomalousness score of the input instance.
                shap_values (np.float64 array of shape (num_features,)): SHAP values, one per
                feature. Positive values mean the feature increases the anomaly score
                (more anomalous), negative values mean it decreases the anomaly score
                (more normal). Returns zeros before any fitting.

        Raises:
            ValueError: If `X` holds NaN.
        """
        x = np.asarray(X)
        if x.dtype.kind in "fc" and bool(np.isnan(x).any()):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        score = self.score_partial(X)

        if self.step == 0:  # nothing fitted yet
            return score, np.zeros(self.num_dimensions, dtype=np.float64)

        self._sync_from_rust()
        # Extract tree structure and compute SHAP values
        (
            trees_features,
            trees_thresholds,
            trees_left,
            trees_right,
            trees_values,
            trees_left_fractions,
        ) = self._treeshap_structure()

        shap_values = treeshap_ensemble(
            x,
            trees_features,
            trees_thresholds,
            trees_left,
            trees_right,
            trees_values,
            self.num_dimensions,
            trees_left_fractions=trees_left_fractions,
        )

        return score, shap_values

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores the next instance against the reference mass profile, and then updates the model with it.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        path = self._path(X)
        score = self._score_path(path)
        self._fit_path(path)

        return score

    def fit_score(
        self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None
    ) -> NDArray[np.float64]:
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if arr.dtype == np.float32:
                out = np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            else:
                out = np.asarray(
                    self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                    dtype=np.float64,
                )
            return out
        return super().fit_score(X, y)
