from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel


class _DenStreamMicroCluster:
    """Micro-cluster for DenStream.

    A micro-cluster maintains a fading summary of the points assigned to it. The weight,
    center, and radius are computed with an exponential fading factor so that recent points
    count more than old points.
    """

    __slots__ = (
        "linear_sum",
        "squared_sum",
        "weight",
        "last_edit_time",
        "creation_time",
        "decaying_factor",
        "_center",
    )

    def __init__(
        self,
        x: NDArray[np.float64],
        timestamp: int,
        decaying_factor: float,
    ) -> None:
        self.linear_sum = x.copy()
        self.squared_sum = x * x
        self.weight = 1.0
        self.last_edit_time = timestamp
        self.creation_time = timestamp
        self.decaying_factor = decaying_factor
        self._center: NDArray[np.float64] | None = None

    def _fading_factor(self, timestamp: int) -> float:
        """Returns the fading factor for the given timestamp."""
        return float(2.0 ** (-self.decaying_factor * (timestamp - self.last_edit_time)))

    def _creation_fading_factor(self, timestamp: int) -> float:
        """Returns the fading factor from creation time to the given timestamp."""
        return float(2.0 ** (-self.decaying_factor * (timestamp - self.creation_time)))

    def calc_weight(self, timestamp: int) -> float:
        """Returns the faded weight at the given timestamp."""
        return self.weight * self._fading_factor(timestamp)

    @property
    def center(self) -> NDArray[np.float64]:
        """Returns the center of the micro-cluster (independent of timestamp)."""
        if self._center is None:
            self._center = self.linear_sum / self.weight
        return self._center

    def radius_with(self, x: NDArray[np.float64], timestamp: int) -> float:
        """Returns the radius the cluster would have if x were inserted, without mutating state."""
        ff = self._fading_factor(timestamp)
        faded_weight = self.weight * ff
        faded_ls = self.linear_sum * ff
        faded_ss = self.squared_sum * ff

        new_weight = faded_weight + 1.0
        new_ls = faded_ls + x
        new_ss = faded_ss + x * x

        inv_nw = 1.0 / new_weight
        # Radius squared = trace(covariance) = sum(E[x_i^2] - E[x_i]^2)
        # = sum(new_ss / new_weight) - sum((new_ls / new_weight)^2)
        mean = new_ls * inv_nw
        diff = np.sum(new_ss * inv_nw - mean * mean)
        return math.sqrt(max(0.0, diff))

    def insert(self, x: NDArray[np.float64], timestamp: int) -> None:
        """Inserts a point into the micro-cluster and updates its statistics."""
        ff = self._fading_factor(timestamp)
        self.linear_sum = self.linear_sum * ff + x
        self.squared_sum = self.squared_sum * ff + x * x
        self.weight = self.weight * ff + 1.0
        self.last_edit_time = timestamp
        self._center = None


class DenStream(BaseModel):
    """DenStream density-based streaming anomaly detector :cite:`cao2006density`.

    DenStream maintains two sets of micro-clusters: potential core micro-clusters (p-micro-clusters)
    that represent dense regions, and outlier micro-clusters (o-micro-clusters) that represent
    sparse regions or noise. On each instance, the algorithm tries to merge the instance into the
    nearest p-micro-cluster; if that fails, it tries the nearest o-micro-cluster; if that also
    fails, it creates a new o-micro-cluster.

    The model has an initialization phase where it collects `init_samples` points and runs a
    DBSCAN-like clustering to create initial p-micro-clusters. After initialization, it processes
    points online.

    The anomaly score of an instance is based on its distance to the nearest micro-cluster and the
    type of micro-cluster it falls into:
    - If it merges into a p-micro-cluster: score is the normalized distance to the cluster center.
    - If it merges into an o-micro-cluster: score is the normalized distance plus a penalty.
    - If it creates a new o-micro-cluster: score is 1.0 (maximum anomaly).

    The model prunes micro-clusters periodically based on their faded weights. P-micro-clusters
    with weight below `beta * mu` are removed. O-micro-clusters with weight below a threshold `xi`
    (which depends on their age and the decaying factor) are removed.

    Micro-cluster prune rule (RFC):

    - Prune every `prune_interval_` time units (T_p). When not given, T_p is computed as
      ceil((1 / lambda) * ln((beta * mu) / (beta * mu - 1))), the number of time units after which
      a micro-cluster of weight beta * mu would fade below the core threshold.

    - P-micro-clusters: removed when their faded weight at the current time is below beta * mu.

    - O-micro-clusters: removed when their faded weight is below xi, where xi equals
      (2^(-lambda * (t - creation_time + T_p)) - 1) / (2^(-lambda * T_p) - 1) with t the current
      time. This keeps an o-micro-cluster only while its weight can still grow above the core
      threshold before the next prune, and prunes it once it is unlikely to become dense.

    Deviations from the paper:

    - The paper defines micro-cluster assignment (p-cluster, o-cluster, or new o-cluster) but not a
      scalar anomaly score. This implementation maps that assignment to a continuous score in
      [0.0, 1.5]: normalized distance for p-cluster merges, normalized distance plus a penalty for
      o-cluster merges, and 1.0 for new o-clusters. This mapping is a PySAD interface choice, not
      part of the paper.

    - The micro-cluster radius is the square root of the trace of the covariance (the root-sum of
      per-feature variances), a common interpretation of the paper's cluster radius.

    Args:
        decaying_factor (float): The fading factor lambda (0 < lambda <= 1). Controls the importance
            of historical data. Higher values mean faster forgetting. Default=0.05.
        epsilon (float): The maximum radius of a micro-cluster. Defines the epsilon neighborhood.
            Default=1.5.
        beta (float): Threshold multiplier for outlier micro-clusters relative to core micro-clusters.
            Must be in (0, 1]. Default=0.5.
        mu (float): Minimum weight for a core micro-cluster. Must satisfy beta * mu > 1.
            Default=3.0.
        init_samples (int): Number of samples to collect during initialization before starting
            the online phase. During initialization, a DBSCAN-like clustering is run on the
            buffered samples to create initial p-micro-clusters. Default=50.
        stream_speed (int): Number of samples per time unit. The timestamp advances every
            `stream_speed` samples. Default=1.
        prune_interval (int): The number of time units between pruning steps (T_p in the paper).
            If not given, computed from decaying_factor, beta, and mu as
            ceil((1/lambda) * log((beta*mu)/(beta*mu-1))). Default=None.

    Attributes:
        p_micro_clusters_ (list[_DenStreamMicroCluster]): The potential core micro-clusters.
        o_micro_clusters_ (list[_DenStreamMicroCluster]): The outlier micro-clusters.
        timestamp_ (int): The current time step.
        prune_interval_ (int): The interval between pruning steps.
    """

    __bibtex__ = """
@inproceedings{cao2006density,
  title={Density-Based Clustering over an Evolving Data Stream with Noise},
  author={Cao, Feng and Ester, Martin and Qian, Weining and Zhou, Aoying},
  booktitle={Proceedings of the Sixth SIAM International Conference on Data Mining},
  pages={328--339},
  year={2006},
  organization={SIAM}
}
"""

    _input_kind = "multivariate"
    _output_kind = "score"
    _has_decision_rule = False
    _is_detector = True
    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        decaying_factor: float = 0.05,
        epsilon: float = 1.5,
        beta: float = 0.5,
        mu: float = 3.0,
        init_samples: int = 50,
        stream_speed: int = 1,
        prune_interval: int | None = None,
    ) -> None:
        if not (0.0 < decaying_factor <= 1.0):
            raise ValueError(f"decaying_factor must be in (0, 1], got {decaying_factor}.")
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon}.")
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"beta must be in (0, 1], got {beta}.")
        if beta * mu <= 1.0:
            raise ValueError(
                f"beta * mu must be > 1, got beta={beta}, mu={mu}, product={beta * mu}."
            )
        if init_samples < 1:
            raise ValueError(f"init_samples must be >= 1, got {init_samples}.")
        if stream_speed < 1:
            raise ValueError(f"stream_speed must be >= 1, got {stream_speed}.")

        self.decaying_factor = decaying_factor
        self.epsilon = epsilon
        self.beta = beta
        self.mu = mu
        self.init_samples = init_samples
        self.stream_speed = stream_speed
        self.prune_interval = prune_interval

        self._py_timestamp = -1
        self._py_initialized = False
        self._py_p_micro_clusters: list[_DenStreamMicroCluster] = []
        self._py_o_micro_clusters: list[_DenStreamMicroCluster] = []
        self._init_buffer: list[NDArray[np.float64]] = []  # buffered points during initialization
        self._n_samples_seen = 0

        # Compute prune interval (T_p) if not provided
        if prune_interval is None:
            self.prune_interval_ = math.ceil(
                (1.0 / decaying_factor) * math.log((beta * mu) / (beta * mu - 1.0))
            )
        else:
            self.prune_interval_ = prune_interval

        # Thresholds
        self._core_threshold = beta * mu  # weight threshold for p-micro-clusters
        self._rust_engine = (
            _kernels.DenStreamEngine(
                decaying_factor=float(decaying_factor),
                epsilon=float(epsilon),
                beta=float(beta),
                mu=float(mu),
                init_samples=int(init_samples),
                stream_speed=int(stream_speed),
                prune_interval=None if prune_interval is None else int(prune_interval),
            )
            if _kernels.should_use_rust(None, _kernels.DenStreamEngine)
            else None
        )

    @property
    def timestamp_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.timestamp)
        return self._py_timestamp

    @timestamp_.setter
    def timestamp_(self, value: int) -> None:
        self._py_timestamp = value

    @property
    def initialized_(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.initialized)
        return self._py_initialized

    @initialized_.setter
    def initialized_(self, value: bool) -> None:
        self._py_initialized = value

    def _rebuild_mc_list(self, tuples: list[Any]) -> list[_DenStreamMicroCluster]:
        out: list[_DenStreamMicroCluster] = []
        for ls, ss, weight, last_edit, created in tuples:
            mc = _DenStreamMicroCluster.__new__(_DenStreamMicroCluster)
            mc.linear_sum = np.asarray(ls, dtype=np.float64)
            mc.squared_sum = np.asarray(ss, dtype=np.float64)
            mc.weight = float(weight)
            mc.last_edit_time = int(last_edit)
            mc.creation_time = int(created)
            mc.decaying_factor = self.decaying_factor
            mc._center = None
            out.append(mc)
        return out

    @property
    def p_micro_clusters_(self) -> list[_DenStreamMicroCluster]:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            p_raw, _ = self._rust_engine.export_clusters()
            return self._rebuild_mc_list(p_raw)
        return self._py_p_micro_clusters

    @p_micro_clusters_.setter
    def p_micro_clusters_(self, value: list[_DenStreamMicroCluster]) -> None:
        self._py_p_micro_clusters = value

    @property
    def o_micro_clusters_(self) -> list[_DenStreamMicroCluster]:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            _, o_raw = self._rust_engine.export_clusters()
            return self._rebuild_mc_list(o_raw)
        return self._py_o_micro_clusters

    @o_micro_clusters_.setter
    def o_micro_clusters_(self, value: list[_DenStreamMicroCluster]) -> None:
        self._py_o_micro_clusters = value

    def _distance(self, a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        """Returns the Euclidean distance between two points."""
        return float(np.linalg.norm(a - b))

    def _get_nearest_cluster(
        self, x: NDArray[np.float64], clusters: list[_DenStreamMicroCluster]
    ) -> tuple[int | None, _DenStreamMicroCluster | None, float]:
        """Returns the index, cluster, and distance of the nearest cluster to x.

        Ties on distance are broken by choosing the first cluster with minimum distance.
        """
        min_dist = float("inf")
        nearest_idx: int | None = None
        nearest_cluster: _DenStreamMicroCluster | None = None
        for i, cluster in enumerate(clusters):
            dist = self._distance(x, cluster.center)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
                nearest_cluster = cluster
        return nearest_idx, nearest_cluster, min_dist

    def _merge_into_cluster(
        self, x: NDArray[np.float64], cluster: _DenStreamMicroCluster, timestamp: int
    ) -> bool:
        """Attempts to merge x into cluster. Returns True if successful."""
        if cluster.radius_with(x, timestamp) <= self.epsilon:
            cluster.insert(x, timestamp)
            return True
        return False

    def _prune_clusters(self) -> None:
        """Removes micro-clusters with faded weight below thresholds."""
        # Prune p-micro-clusters
        self.p_micro_clusters_ = [
            c
            for c in self.p_micro_clusters_
            if c.calc_weight(self.timestamp_) >= self._core_threshold
        ]

        # Prune o-micro-clusters
        # xi = (2^(-lambda * (t - creation_time + T_p)) - 1) / (2^(-lambda * T_p) - 1)
        denom = 2.0 ** (-self.decaying_factor * self.prune_interval_) - 1.0
        if math.isclose(denom, 0.0):
            # Avoid division by zero when prune_interval is 0
            return

        new_o_clusters = []
        for cluster in self.o_micro_clusters_:
            # Paper's formula: xi depends only on age (t - creation_time) and lambda, T_p
            # Not on the cluster's current weight
            creation_fade = cluster._creation_fading_factor(self.timestamp_ + self.prune_interval_)
            xi = (creation_fade - 1.0) / denom
            if cluster.calc_weight(self.timestamp_) >= xi:
                new_o_clusters.append(cluster)
        self.o_micro_clusters_ = new_o_clusters

    def _expand_cluster(
        self,
        points: NDArray[np.float64],
        labels: NDArray[np.intp],
        seed_neighbors: NDArray[np.intp],
        cluster_id: int,
    ) -> None:
        """Expand a DBSCAN seed cluster across density-reachable buffer points."""
        seed_set = list(seed_neighbors)
        for idx in seed_set:
            if labels[idx] != -1:
                continue
            labels[idx] = cluster_id
            distances_idx = np.linalg.norm(points - points[idx], axis=1)
            neighbors_idx = np.nonzero(distances_idx <= self.epsilon)[0]
            if len(neighbors_idx) < self.mu:
                continue
            for n_idx in neighbors_idx:
                if labels[n_idx] == -1:
                    labels[n_idx] = cluster_id
                    seed_set.append(n_idx)

    def _initialize_clusters(self) -> None:
        """Runs DBSCAN-like clustering on buffered points to create initial p-micro-clusters."""
        if len(self._init_buffer) < 2:
            for point in self._init_buffer:
                mc = _DenStreamMicroCluster(point, self.timestamp_, self.decaying_factor)
                self.o_micro_clusters_.append(mc)
            return

        points = np.array(self._init_buffer)
        n_points = len(points)
        labels: NDArray[np.intp] = np.full(n_points, -1, dtype=int)
        cluster_id = 0

        for i in range(n_points):
            if labels[i] != -1:
                continue
            distances = np.linalg.norm(points - points[i], axis=1)
            neighbors = np.nonzero(distances <= self.epsilon)[0]
            if len(neighbors) < self.mu:
                continue
            labels[i] = cluster_id
            self._expand_cluster(points, labels, neighbors, cluster_id)
            cluster_id += 1

        for c_id in range(cluster_id):
            cluster_points = points[labels == c_id]
            mc = _DenStreamMicroCluster(cluster_points[0], self.timestamp_, self.decaying_factor)
            for point in cluster_points[1:]:
                mc.insert(point, self.timestamp_)
            self.p_micro_clusters_.append(mc)

        for point in points[labels == -1]:
            mc = _DenStreamMicroCluster(point, self.timestamp_, self.decaying_factor)
            self.o_micro_clusters_.append(mc)

    def _insert_online(self, X: NDArray[np.float64]) -> None:
        """Insert one instance into the nearest p-micro-cluster, o-micro-cluster, or create new."""
        if self.p_micro_clusters_:
            _, nearest_p, _ = self._get_nearest_cluster(X, self.p_micro_clusters_)
            if nearest_p is not None and self._merge_into_cluster(X, nearest_p, self.timestamp_):
                return

        if self.o_micro_clusters_:
            idx, nearest_o, _ = self._get_nearest_cluster(X, self.o_micro_clusters_)
            if nearest_o is not None and self._merge_into_cluster(X, nearest_o, self.timestamp_):
                if (
                    nearest_o.calc_weight(self.timestamp_) > self._core_threshold
                    and idx is not None
                ):
                    self.o_micro_clusters_.pop(idx)
                    self.p_micro_clusters_.append(nearest_o)
                return

        self.o_micro_clusters_.append(
            _DenStreamMicroCluster(X, self.timestamp_, self.decaying_factor)
        )

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> DenStream:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int or None): Ignored since the model is unsupervised (Default=None).

        Returns:
            DenStream: The model itself.
        """
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            if not _kernels._verify_active:
                return self
        X = np.asarray(X, dtype=np.float64)

        self._n_samples_seen += 1

        # Control stream speed: advance timestamp every stream_speed instances
        if self._n_samples_seen % self.stream_speed == 0:
            self._py_timestamp += 1

        # Initialization phase: buffer points until we have init_samples
        if not self._py_initialized:
            self._init_buffer.append(X.copy())
            if len(self._init_buffer) >= self.init_samples:
                self._initialize_clusters()
                self._py_initialized = True
                self._init_buffer = []  # Clear buffer
            return self

        self._insert_online(X)

        # Periodic pruning
        if self._py_timestamp > 0 and self._py_timestamp % self.prune_interval_ == 0:
            self._prune_clusters()

        return self

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        The score is based on the distance to the nearest micro-cluster and its type:
        - Merges into p-micro-cluster: normalized distance (0 to 1)
        - Merges into o-micro-cluster: normalized distance + penalty (0.5 to 1.5)
        - Creates new o-micro-cluster: 1.0

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The anomaly score (higher means more anomalous).
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
            if not _kernels._verify_active:
                return s_rs
        else:
            s_rs = None
        X = np.asarray(X, dtype=np.float64)

        if not self._py_initialized:
            # Not enough data to score, return 0
            s_py = 0.0
        else:
            # Check distance to nearest p-micro-cluster
            min_p_dist = float("inf")
            nearest_p = None
            for cluster in self._py_p_micro_clusters:
                dist = self._distance(X, cluster.center)
                if dist < min_p_dist:
                    min_p_dist = dist
                    nearest_p = cluster

            # Check distance to nearest o-micro-cluster
            min_o_dist = float("inf")
            nearest_o = None
            for cluster in self._py_o_micro_clusters:
                dist = self._distance(X, cluster.center)
                if dist < min_o_dist:
                    min_o_dist = dist
                    nearest_o = cluster

            if nearest_p is not None and min_p_dist <= self.epsilon:
                s_py = min_p_dist / self.epsilon
            elif nearest_o is not None and min_o_dist <= self.epsilon:
                s_py = 0.5 + 0.5 * (min_o_dist / self.epsilon)
            else:
                s_py = 1.0

        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"DenStream verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels._verify_active
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            if y is not None and len(X) != len(y):
                raise ValueError("X and y must have the same length.")
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
