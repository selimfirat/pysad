from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float, _int_at_least


class SedanSpot(BaseModel):
    """Scores each edge of a graph stream by bridge anomaly on a bounded reservoir sample :cite:`eswaran2018sedanspot`.

    SedanSpot (Eswaran and Faloutsos, ICDM 2018) keeps a reservoir of at most ``sample_size`` edges,
    chosen with rate-based reservoir sampling: the first ``sample_size`` edges are kept, and each later
    edge replaces a uniformly chosen reservoir edge with probability ``sample_size / num_fitted``.
    Memory stays O(``sample_size``) and the cost of one call stays independent of the stream length.

    Each incoming edge ``[source, destination]`` is scored against the reservoir before it is added.
    The score is the product of two terms. The bridge term is one minus the personalized PageRank
    reachability of the destination from the source, computed by power iteration with ``num_walks``
    propagation steps and restart probability ``restart_prob``. An edge that bridges two parts of the
    graph that barely reach each other gets a high bridge score. The burstiness term is
    ``1 / (1 + min(degree(source), degree(destination)))`` over the reservoir, so edges touching a
    novel or low-degree node score higher. Higher scores mean more anomalous edges.

    This implementation follows the reference implementation
    (https://github.com/dhivyaeswaran/sedanspot, Apache-2.0) for the reservoir sampling and the
    bridge idea. Deviations from the paper:

    - The paper scores each edge against the full graph seen so far with explicit timestamps. This
      class scores against a bounded reservoir sample and uses no timestamps.
    - The paper uses Monte-Carlo random walks. This class uses deterministic power iteration for the
      personalized PageRank reachability, so ``score_partial`` is deterministic given the reservoir
      and does not mutate state.
    - The paper takes a timestamp with each edge and groups equal timestamps into one tick. PySAD
      gets no timestamp, so every ``tick_size`` edges form one tick, as in
      :class:`~pysad.models.MIDAS`. The tick is stored with each reservoir edge, but scoring uses the
      reservoir structure rather than per-tick counts.
    - The paper's burstiness is a rate over time ticks. This class uses reservoir degrees as a
      bounded proxy, which keeps memory and per-call cost independent of the stream length.

    Args:
        sample_size (int): The maximum number of edges kept in the reservoir (Default=50).
        tick_size (int): The number of edges that form one time tick (Default=1).
        num_walks (int): The number of power-iteration steps for the reachability score (Default=10).
        restart_prob (float): The restart probability of the reachability walk, in (0, 1)
            (Default=0.15).
        random_state (int, np.random.RandomState or None): Seed or random number generator for
            reservoir sampling. None draws from NumPy's global random state, which
            `pysad.utils.fix_seed` seeds (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import SedanSpot
        >>> model = SedanSpot(sample_size=20, random_state=0)
        >>> _ = model.fit_score(np.tile([[0.0, 1.0], [1.0, 2.0], [2.0, 0.0]], (4, 1)))
        >>> model.score_partial(np.array([10.0, 11.0])) > model.score_partial(np.array([0.0, 1.0]))
        True
    """

    __bibtex__ = r"""
@InProceedings{eswaran2018sedanspot,
  author    = {Eswaran, Danai and Faloutsos, Christos},
  title     = {SedanSpot: Detecting Anomalies in Edge Streams},
  booktitle = {2018 IEEE International Conference on Data Mining (ICDM)},
  year      = {2018},
  pages     = {95--104},
  publisher = {IEEE},
  doi       = {10.1109/ICDM.2018.0018}
}
"""

    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = "edge"
    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "score"

    def __init__(
        self,
        sample_size: int = 50,
        tick_size: int = 1,
        num_walks: int = 10,
        restart_prob: float = 0.15,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.sample_size = _int_at_least(sample_size, "sample_size", 1)
        self.tick_size = _int_at_least(tick_size, "tick_size", 1)
        self.num_walks = _int_at_least(num_walks, "num_walks", 1)
        self.restart_prob = _finite_float(restart_prob, "restart_prob")
        if not 0.0 < self.restart_prob < 1.0:
            raise ValueError(f"restart_prob must be in (0, 1), got {self.restart_prob}.")
        self.random_state = random_state
        self._py_num_fitted = 0
        self._py_reservoir: list[tuple[int, int, int]] = []
        self._rng: np.random.RandomState | None = (
            None if random_state is None else check_random_state(random_state)
        )
        self._rust_engine = (
            _kernels.SedanSpotEngine(
                sample_size=int(self.sample_size),
                tick_size=int(self.tick_size),
                num_walks=int(self.num_walks),
                restart_prob=float(self.restart_prob),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.SedanSpotEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    @property
    def num_fitted_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.num_fitted)
        return self._py_num_fitted

    @num_fitted_.setter
    def num_fitted_(self, value: int) -> None:
        self._py_num_fitted = int(value)

    @property
    def reservoir_(self) -> list[tuple[int, int, int]]:
        if self._rust_engine is not None and not _kernels._verify_active:
            return list(self._rust_engine.reservoir())
        return self._py_reservoir

    @reservoir_.setter
    def reservoir_(self, value: list[tuple[int, int, int]]) -> None:
        self._py_reservoir = list(value)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> SedanSpot:
        """Adds the next edge to the bounded reservoir sample.

        Args:
            X (np.float64 array of shape (2,)): The edge to fit, as ``[source, destination]``.
            y (int): Ignored since the model is unsupervised (Default=None).

        Raises:
            ValueError: If any edge does not have exactly two values.

        Returns:
            object: The model itself.
        """
        if self._rust_engine is not None:
            _kernels.sync_rust_rng(self, self._rust_engine)
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if not _kernels._verify_active:
                return self
        return self._fit_partial_py(X)

    def _fit_partial_py(self, X: NDArray[np.float64]) -> SedanSpot:
        if X.shape[0] != 2:
            raise ValueError(
                f"SedanSpot takes each edge as [source, destination], got {X.shape[0]} values."
            )
        edge = (int(X[0]), int(X[1]), self._py_num_fitted // self.tick_size)
        if len(self._py_reservoir) < self.sample_size:
            self._py_reservoir.append(edge)
        else:
            rng = self._rng if self._rng is not None else check_random_state(None)
            j = int(rng.randint(0, self._py_num_fitted + 1))
            if j < self.sample_size:
                self._py_reservoir[j] = edge
        self._py_num_fitted += 1
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the next edge by bridge anomaly on the current reservoir. This method does not change the model.

        Args:
            X (np.float64 array of shape (2,)): The edge to score, as ``[source, destination]``.

        Returns:
            float: The anomalousness score of the edge, in [0, 1]. Higher scores represent more
                anomalous edges.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_partial_py(arr)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"SedanSpot verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[np.float64]) -> float:
        if X.shape[0] != 2:
            raise ValueError(
                f"SedanSpot takes each edge as [source, destination], got {X.shape[0]} values."
            )
        u = int(X[0])
        v = int(X[1])
        if self._py_num_fitted == 0 or not self._py_reservoir:
            return 0.0

        adj: dict[int, list[int]] = {}
        deg: dict[int, int] = {}
        for a, b, _tick in self._py_reservoir:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1

        reach = self._reach_probability(u, v, adj)
        bridge = 1.0 - reach
        burst = 1.0 / (1.0 + min(deg.get(u, 0), deg.get(v, 0)))
        return float(bridge * burst)

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one edge in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            _kernels.sync_rust_rng(self, self._rust_engine)
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> SedanSpot:
        """Fits a batch of edges in order."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, require_finite=True, expected_cols=2
                )
            )
            is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a batch of edges without mutating state."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, require_finite=True, expected_cols=2
                )
            )
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a batch of edges in prequential order."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, require_finite=True, expected_cols=2
                )
            )
            is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)

    def _reach_probability(self, u: int, v: int, adj: dict[int, list[int]]) -> float:
        """Returns the personalized PageRank reachability of `v` from `u` on the reservoir graph."""
        nodes = set(adj)
        nodes.add(u)
        nodes.add(v)
        p: dict[int, float] = {node: 0.0 for node in nodes}
        p[u] = 1.0
        restart = self.restart_prob
        for _ in range(self.num_walks):
            new_p: dict[int, float] = {
                node: restart * (1.0 if node == u else 0.0) for node in nodes
            }
            for node, prob in p.items():
                if prob == 0.0:
                    continue
                neighbors = adj.get(node)
                if not neighbors:
                    new_p[node] += (1.0 - restart) * prob
                else:
                    share = (1.0 - restart) * prob / len(neighbors)
                    for nb in neighbors:
                        new_p[nb] += share
            p = new_p
        return p.get(v, 0.0)
