from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.models.incremental_lof import IncrementalLOF, _lof

# The number of weighted c-means iterations used to merge two summaries, I2 in the paper.
_MERGE_ITERATIONS = 10


class MiLOF(IncrementalLOF):
    """Scores each instance by its local outlier factor (LOF) in a bounded memory that summarizes older points :cite:`salehi2016fast`.

    MiLOF keeps `window_size` recent raw points and `num_summaries` cluster centers that summarize older points, so the memory stays bounded at `window_size + num_summaries` points instead of growing with the stream. Every time the window fills, the algorithm clusters the oldest half of the window into `num_summaries` centers with c-means, keeps the newest half intact, and deletes the oldest half. If a previous summary exists, the new centers are merged with it by weighted c-means, where the weight of a center is the number of raw points it represents. `score_partial` returns the LOF of the instance against the current raw points and cluster centers, without inserting it, so scoring does not change the model state. Until the memory holds more than `num_neighbors` points, the score is 0.

    Deviations from the paper: the paper stops the nearest-neighbor search as soon as a cluster center is among the first `num_neighbors - 1` neighbors, because the remaining neighbors lie in the same cluster. This model treats cluster centers as ordinary neighbors and does not implement that early stop. The paper stores the LOF of each cluster center, but this model only keeps its k-distance and reachability distance, which are all that scoring needs; the center LOF is not stored. The paper does not describe empty clusters, which c-means leaves when the stream holds repeated points. This model keeps an empty cluster in place during the merge. It uses the mean k-distance and reachability distance over the summarized points for the statistics of an empty cluster. Summarizing the oldest half of the window whenever it fills is the paper's own rule (Algorithm 2 and Section 4.1), and the default `window_size` of 1000 and `num_summaries` of 10 are choices of this implementation.

    Args:
        num_neighbors (int): The number of nearest neighbors, k in the paper (Default=10).
        window_size (int): The number of recent raw points kept, b in the paper. Must be even and at least `2 * num_neighbors + 2` (Default=1000).
        num_summaries (int): The number of cluster centers summarizing older points, c in the paper. Must be between 1 and `window_size // 2` (Default=10).
        random_state (int, np.random.RandomState or None): The seed or random number generator for the c-means clustering. None draws from NumPy's global random state (Default=None).
    """

    def __init__(
        self,
        num_neighbors: int = 10,
        window_size: int = 1000,
        num_summaries: int = 10,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        if window_size % 2 != 0:
            raise ValueError(f"window_size must be even, got {window_size}.")
        if window_size < 2 * num_neighbors + 2:
            raise ValueError(
                f"window_size must be at least 2 * num_neighbors + 2 = {2 * num_neighbors + 2}, got {window_size}."
            )
        half = window_size // 2
        if num_summaries < 1 or num_summaries > half:
            raise ValueError(
                f"num_summaries must be between 1 and window_size // 2 = {half}, got {num_summaries}."
            )
        super().__init__(num_neighbors=num_neighbors, window_size=window_size)
        self.num_summaries = num_summaries
        self.random_state = random_state
        # The generator of the c-means clustering. It is resolved once, so that the clustering of
        # each summary continues the same random stream.
        self._rng = None if random_state is None else check_random_state(random_state)
        # The cluster centers summarizing older points, and the number of raw points each center represents.
        self._py_centers: NDArray[np.float64] | None = None
        self._py_center_weights: NDArray[np.float64] | None = None
        self._py_center_k_dists: NDArray[np.float64] | None = None
        self._py_center_reach_dists: NDArray[np.float64] | None = None
        # The previous summary, used to merge with the new one.
        self._prev_centers: NDArray[np.float64] | None = None
        self._prev_weights: NDArray[np.float64] | None = None
        self._prev_k_dists: NDArray[np.float64] | None = None
        self._prev_reach_dists: NDArray[np.float64] | None = None
        # The number of completed summarization steps. The first step has no previous summary to merge.
        self._py_merge_step = 0
        self._milof_rust_engine = (
            _kernels.MilofEngine(
                num_neighbors=int(num_neighbors),
                window_size=int(window_size),
                num_summaries=int(num_summaries),
                seed=0,
            )
            if type(self) is MiLOF and _kernels.should_use_rust(None, _kernels.MilofEngine)
            else None
        )
        self._rust_engine = self._milof_rust_engine

    @property
    def centers_(self) -> NDArray[np.float64] | None:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            c = self._milof_rust_engine.centers
            return None if c is None else np.asarray(c, dtype=np.float64)
        return self._py_centers

    @centers_.setter
    def centers_(self, value: NDArray[np.float64] | None) -> None:
        self._py_centers = value

    @property
    def center_weights_(self) -> NDArray[np.float64] | None:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            w = self._milof_rust_engine.center_weights
            return None if w is None else np.asarray(w, dtype=np.float64)
        return self._py_center_weights

    @center_weights_.setter
    def center_weights_(self, value: NDArray[np.float64] | None) -> None:
        self._py_center_weights = value

    @property
    def center_k_dists_(self) -> NDArray[np.float64] | None:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            kd = self._milof_rust_engine.center_k_dists
            return None if kd is None else np.asarray(kd, dtype=np.float64)
        return self._py_center_k_dists

    @center_k_dists_.setter
    def center_k_dists_(self, value: NDArray[np.float64] | None) -> None:
        self._py_center_k_dists = value

    @property
    def center_reach_dists_(self) -> NDArray[np.float64] | None:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            rd = self._milof_rust_engine.center_reach_dists
            return None if rd is None else np.asarray(rd, dtype=np.float64)
        return self._py_center_reach_dists

    @center_reach_dists_.setter
    def center_reach_dists_(self, value: NDArray[np.float64] | None) -> None:
        self._py_center_reach_dists = value

    @property
    def _merge_step(self) -> int:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._milof_rust_engine.merge_step)
        return self._py_merge_step

    @_merge_step.setter
    def _merge_step(self, value: int) -> None:
        self._py_merge_step = value

    def _run_rust_summary(self) -> None:
        assert self._milof_rust_engine is not None
        if self._rng is None:
            self._rng = check_random_state(self.random_state)
        saved_rng_state = self._rng.get_state() if _kernels.is_verify_mode() else None
        old, old_k, old_r = self._milof_rust_engine.extract_old_half()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            km = KMeans(
                n_clusters=self.num_summaries,
                random_state=self._rng,
                n_init=10,
            ).fit(old)
        if saved_rng_state is not None:
            self._rng.set_state(saved_rng_state)
        labels = km.labels_
        centers = np.asarray(km.cluster_centers_, dtype=np.float64)
        weights = np.bincount(labels, minlength=self.num_summaries).astype(np.float64)
        k_dists = np.empty(self.num_summaries, dtype=np.float64)
        reach_dists = np.empty(self.num_summaries, dtype=np.float64)
        fallback_k = float(old_k.mean())
        fallback_r = float(old_r.mean())
        for j in range(self.num_summaries):
            members = labels == j
            if members.any():
                k_dists[j] = float(old_k[members].mean())
                with np.errstate(divide="ignore", invalid="ignore"):
                    reach_dists[j] = float(1.0 / np.mean(1.0 / old_r[members]))
            else:
                k_dists[j] = fallback_k
                reach_dists[j] = fallback_r
        self._milof_rust_engine.apply_summary(centers, weights, k_dists, reach_dists)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> MiLOF:
        """Inserts the instance into the window, and summarizes the oldest half into cluster centers when the window is full.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._milof_rust_engine is not None:
            full = self._milof_rust_engine.fit_insert_only(np.asarray(X, dtype=np.float64).ravel())
            if full:
                self._run_rust_summary()
            if not _kernels.is_verify_mode():
                self.num_instances_ = int(self._milof_rust_engine.num_instances)
                return self

        super().fit_partial(X)
        if self.num_instances_ == self.window_size:
            self._summarize_and_merge()
        return self

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._milof_rust_engine is not None and not _kernels.is_verify_mode():
            arr = np.asarray(X, dtype=np.float64).ravel()
            score = float(self._milof_rust_engine.score_partial(arr))
            if self._milof_rust_engine.fit_insert_only(arr):
                self._run_rust_summary()
            self.num_instances_ = int(self._milof_rust_engine.num_instances)
            return score
        return super().fit_score_partial(X, y)

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._milof_rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            if y is not None and len(X) != len(y):
                raise ValueError("X and y must have the same length.")
            arr = np.asarray(X, dtype=np.float64)
            n = len(arr)
            if n == 0:
                return np.empty(0, dtype=np.float64)
            out = np.empty(n, dtype=np.float64)
            idx = 0
            while idx < n:
                chunk, next_idx, hit_full = self._milof_rust_engine.fit_score_until_full(arr, idx)
                out[idx:next_idx] = np.asarray(chunk, dtype=np.float64)
                if hit_full:
                    self._run_rust_summary()
                idx = next_idx
            self.num_instances_ = int(self._milof_rust_engine.num_instances)
            return out
        return super().fit_score(X, y)

    def _candidate_matrix(self) -> NDArray[np.float64]:
        """The candidate neighbor set: the cluster centers followed by the raw points in the window.

        Centers occupy the combined indices ``[0, num_centers)`` and are stable across insertions,
        while raw point ``s`` occupies combined index ``num_centers + s``.
        """
        n = self.num_instances_
        if self.centers_ is None:
            return self.X_[:n]
        return np.vstack([self.centers_, self.X_[:n]])

    def _num_centers(self) -> int:
        return 0 if self.centers_ is None else self.centers_.shape[0]

    def _k_dist_of(self, combined: NDArray[np.intp]) -> NDArray[np.float64]:
        """The k-distance of each combined neighbor index: a center's k-distance, or a raw point's."""
        c = self._num_centers()
        out = np.empty(combined.shape, dtype=np.float64)
        is_center = combined < c
        if np.any(is_center) and self.center_k_dists_ is not None:
            out[is_center] = self.center_k_dists_[combined[is_center]]
        if np.any(~is_center):
            out[~is_center] = self.k_dists_[combined[~is_center] - c]
        return out

    def _update_neighbors(self, idx: NDArray[np.intp], exclude: int | None = None) -> None:
        # Recomputes the k nearest neighbors of the raw points in slots idx against the cluster
        # centers and the raw points, so centers stay candidate neighbors of the kept points.
        c = self._num_centers()
        cand = self._candidate_matrix()  # (num_centers + num_instances_, D)
        dists = cdist(self.X_[idx], cand)  # (len(idx), num_centers + num_instances_)
        dists[np.arange(len(idx)), c + idx] = np.inf  # a point is not its own neighbor
        if exclude is not None:
            dists[:, c + exclude] = np.inf
        neighbors = np.argpartition(dists, self.num_neighbors - 1, axis=1)[:, : self.num_neighbors]
        self.neighbors_[idx] = neighbors
        self.neighbor_dists_[idx] = np.take_along_axis(dists, neighbors, axis=1)
        self.k_dists_[idx] = self.neighbor_dists_[idx].max(axis=1)

    def _update_reach_dists(self, idx: NDArray[np.intp]) -> None:
        # reach-dist(q, o) = max(k-distance(o), d(q, o)) for each neighbor o of q; a center's
        # k-distance is its stored center k-distance.
        reach = np.maximum(self._k_dist_of(self.neighbors_[idx]), self.neighbor_dists_[idx])
        self.reach_dists_[idx] = reach.mean(axis=1)

    def _reverse_neighbors(self, updated: NDArray[np.intp]) -> NDArray[np.intp]:
        # The raw points whose lrd changes when the k-distances of `updated` change: `updated`,
        # and each raw neighbor q of an updated point o that has o as a neighbor too. Cluster
        # centers have no neighbor list of their own and are never updated, so they are not
        # propagated through here.
        c = self._num_centers()
        candidates = self.neighbors_[updated]  # (len(updated), k), combined indices
        is_raw = candidates >= c
        raw_slots = np.where(is_raw, candidates - c, 0)
        neighbor_of = self.neighbors_[raw_slots]  # (len(updated), k, k), combined indices
        target = c + updated[:, None, None]  # combined index of each updated raw point
        has_o = (neighbor_of == target).any(axis=2) & is_raw
        return np.union1d(updated, raw_slots[has_o])

    def _insert(self, p: int) -> None:
        # Insertion of the instance in slot p. Cluster centers remain candidate neighbors of the
        # existing points, and only the centers' own statistics are postponed (they keep the values
        # computed at the last summarization).
        n = self.num_instances_
        c = self._num_centers()
        dists = cdist(self.X_[p : p + 1], self._candidate_matrix())[0]  # (c + n,)
        dists[c + p] = np.inf  # a point is not its own neighbor
        neighbors = np.argpartition(dists, self.num_neighbors - 1)[: self.num_neighbors]
        self.neighbors_[p] = neighbors
        self.neighbor_dists_[p] = dists[neighbors]
        self.k_dists_[p] = dists[neighbors].max()

        dists_to_raw = dists[c : c + n]  # distance from the new point to each raw point
        updated = np.flatnonzero(dists_to_raw < self.k_dists_[:n])
        if updated.size:
            farthest = self.neighbor_dists_[updated].argmax(axis=1)
            self.neighbors_[updated, farthest] = c + p
            self.neighbor_dists_[updated, farthest] = dists_to_raw[updated]
            self.k_dists_[updated] = self.neighbor_dists_[updated].max(axis=1)

        self._update_reach_dists(np.concatenate([self._reverse_neighbors(updated), np.array([p])]))

    def _summarize_and_merge(self) -> None:
        # Cluster the oldest half of the window into `num_summaries` centers, keep the newest half,
        # merge with the previous summary if there is one, then rebuild the neighbors of the kept
        # points against the kept raw points and the cluster centers (Algorithm 2, lines 7-8).
        half = self.window_size // 2
        old = self.X_[:half]  # the oldest half, in arrival order
        new = self.X_[half : self.window_size]  # the newest half, kept intact

        if self._rng is None:
            self._rng = check_random_state(self.random_state)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            km = KMeans(
                n_clusters=self.num_summaries,
                random_state=self._rng,
                n_init=10,
            ).fit(old)
        labels = km.labels_
        centers: NDArray[np.float64] = km.cluster_centers_
        weights: NDArray[np.float64] = np.bincount(labels, minlength=self.num_summaries).astype(
            np.float64
        )

        k_dists: NDArray[np.float64] = np.empty(self.num_summaries)
        reach_dists: NDArray[np.float64] = np.empty(self.num_summaries)
        fallback_k = self.k_dists_[:half].mean()
        fallback_r = self.reach_dists_[:half].mean()
        for j in range(self.num_summaries):
            members = labels == j
            if members.any():
                # A center's k-distance is the mean of its members' k-distances. A center's lrd is
                # the mean of its members' lrds, i.e. the harmonic mean of their mean reachability
                # distances (Def. 3 and Eq. 6 of the paper).
                k_dists[j] = self.k_dists_[:half][members].mean()
                member_reach = self.reach_dists_[:half][members]
                with np.errstate(divide="ignore", invalid="ignore"):
                    reach_dists[j] = 1.0 / np.mean(1.0 / member_reach)
            else:
                # An empty cluster has no members; fall back to the mean over the oldest half.
                k_dists[j] = fallback_k
                reach_dists[j] = fallback_r

        centers, weights, k_dists, reach_dists = self._merge_with_previous(
            centers, weights, k_dists, reach_dists
        )

        self.X_[:half] = new
        self.num_instances_ = half
        self._next = half

        self.centers_ = centers
        self.center_weights_ = weights
        self.center_k_dists_ = k_dists
        self.center_reach_dists_ = reach_dists
        self._prev_centers = centers
        self._prev_weights = weights
        self._prev_k_dists = k_dists
        self._prev_reach_dists = reach_dists
        self._merge_step += 1

        # Rebuild the kept points' neighbors against the kept raw points and the cluster centers,
        # so that a center can set the k-distance and reachability distance of a kept point and
        # remains a candidate neighbor of the kept points (Section 4.2.3 and Algorithm 2, line 23).
        self._update_neighbors(np.arange(half), exclude=None)
        self._update_reach_dists(np.arange(half))

    def _merge_with_previous(
        self,
        centers: NDArray[np.float64],
        weights: NDArray[np.float64],
        k_dists: NDArray[np.float64],
        reach_dists: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._merge_step <= 0 or self._prev_centers is None or self._prev_weights is None:
            return centers, weights, k_dists, reach_dists
        if self._prev_k_dists is None or self._prev_reach_dists is None:
            return centers, weights, k_dists, reach_dists
        return self._merge(
            centers,
            weights,
            k_dists,
            reach_dists,
            self._prev_centers,
            self._prev_weights,
            self._prev_k_dists,
            self._prev_reach_dists,
        )

    def _merge(
        self,
        centers: NDArray[np.float64],
        weights: NDArray[np.float64],
        k_dists: NDArray[np.float64],
        reach_dists: NDArray[np.float64],
        prev_centers: NDArray[np.float64],
        prev_weights: NDArray[np.float64],
        prev_k_dists: NDArray[np.float64],
        prev_reach_dists: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        # Merges the current and previous summaries with weighted c-means, minimizing the weighted
        # squared distance to the merged centers. The weight of a center is the number of raw points
        # it represents (Equation 10 and 11 of the paper). A merged center's lrd is the weighted
        # mean of its members' lrds, so its reachability distance is the weighted harmonic mean of
        # their reachability distances.
        num = self.num_summaries
        points = np.vstack([centers, prev_centers])  # (2c, D)
        w = np.concatenate([weights, prev_weights])  # (2c,)
        k_all = np.concatenate([k_dists, prev_k_dists])  # (2c,)
        r_all = np.concatenate([reach_dists, prev_reach_dists])  # (2c,)
        merged = centers.copy()
        for _ in range(_MERGE_ITERATIONS):
            dists = cdist(points, merged)  # (2c, c)
            assign = dists.argmin(axis=1)
            for j in range(num):
                # A center with no points has a weight of 0, so it does not move the merged center.
                mask = (assign == j) & (w > 0.0)
                if mask.any():
                    merged[j] = (points[mask] * w[mask, None]).sum(axis=0) / w[mask].sum()
        dists = cdist(points, merged)
        assign = dists.argmin(axis=1)
        new_weights = np.empty(num)
        new_k_dists = np.empty(num)
        new_reach_dists = np.empty(num)
        for j in range(num):
            # A center with no points has a weight of 0, so it does not change the statistics of the
            # merged center.
            mask = (assign == j) & (w > 0.0)
            wj = w[mask]
            if mask.any():
                new_weights[j] = wj.sum()
                new_k_dists[j] = (wj * k_all[mask]).sum() / wj.sum()
                # The weighted harmonic mean of the reachability distances. A reachability distance
                # of 0 has an infinite reciprocal, so the harmonic mean is 0.
                with np.errstate(divide="ignore", invalid="ignore"):
                    new_reach_dists[j] = wj.sum() / (wj / r_all[mask]).sum()
            else:
                # Keep the current center if the merge assigns no weighted point to it.
                new_weights[j] = weights[j]
                new_k_dists[j] = k_dists[j]
                new_reach_dists[j] = reach_dists[j]
        return merged, new_weights, new_k_dists, new_reach_dists

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the instance by its LOF against the current raw points and cluster centers, without inserting it.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The LOF of the instance. Higher scores represent more anomalous instances.
        """
        if self._milof_rust_engine is not None:
            s_rs = float(self._milof_rust_engine.score_partial(np.asarray(X, dtype=np.float64).ravel()))
            if not _kernels.is_verify_mode():
                return s_rs
        else:
            s_rs = None

        n = self.num_instances_
        centers = self._py_centers
        c = 0 if centers is None else centers.shape[0]
        if n + c <= self.num_neighbors:
            s_py = 0.0
        else:
            raw = self.X_[:n]
            cand = raw if (c == 0 or centers is None) else np.vstack([raw, centers])
            dists = cdist(np.atleast_2d(X), cand)[0]  # (n + c,)
            neighbors = np.argpartition(dists, self.num_neighbors - 1)[: self.num_neighbors]
            dist_n = dists[neighbors]  # (num_neighbors,)

            is_center = neighbors >= n
            raw_idx = neighbors[~is_center]
            center_idx = neighbors[is_center] - n

            center_k_dists = self._py_center_k_dists
            center_reach_dists = self._py_center_reach_dists
            reach = np.empty(self.num_neighbors)
            neighbor_reach = np.empty(self.num_neighbors)
            if raw_idx.size:
                reach[~is_center] = np.maximum(self.k_dists_[raw_idx], dist_n[~is_center])
                neighbor_reach[~is_center] = self.reach_dists_[raw_idx]
            if center_idx.size and center_k_dists is not None and center_reach_dists is not None:
                reach[is_center] = np.maximum(center_k_dists[center_idx], dist_n[is_center])
                neighbor_reach[is_center] = center_reach_dists[center_idx]

            s_py = float(_lof(reach.mean(keepdims=True), neighbor_reach[None])[0])

        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-9, f"MiLOF verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py
