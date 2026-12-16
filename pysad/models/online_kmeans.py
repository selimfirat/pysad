from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel

_UNINITIALIZED_CENTERS_ERROR = "Centers are not initialized."


class OnlineKMeans(BaseModel):
    """Scores each instance by its squared Euclidean distance to the nearest center of the online k-means clustering of Liberty et al. :cite:`liberty2016online`.

    The model follows Algorithm 2 of the paper, the fully online algorithm, which needs no estimate of the stream length or of the optimal cost. The first ``num_clusters + 1`` distinct instances become centers. Half of the smallest squared distance between two of them is the lower bound ``w*`` on the optimal cost, and the facility cost starts at ``f = w* / num_clusters``. Every later instance ``v`` opens a new center at ``v`` with probability ``min(D(v, C)^2 / f, 1)``, where ``D(v, C)`` is the distance of ``v`` to the nearest center. When ``3 * num_clusters * (1 + log(n))`` centers have opened since the last doubling, where ``n`` is the number of instances so far, the facility cost doubles and the count restarts.

    The score of an instance is ``D(v, C)^2``. Before the first instance is fitted, the score is 0. ``fit_score_partial`` scores an instance before it updates the centers with it. The model keeps at most ``max_centers`` centers. When it opens a center while it already has ``max_centers``, it removes the oldest center.

    Deviations from the paper: the paper never removes a center, so its number of centers grows with the stream, ``O(num_clusters * log(n) * log(gamma * n))`` in expectation by Theorem 3, where ``gamma`` is the ratio of the largest to the smallest distance between two instances. The limit ``max_centers`` and the removal of the oldest center are not in the paper; they keep the memory and the cost of each call fixed. The facility cost and the count of opened centers do not change when a center is removed. The paper does not give the base of the logarithm; this model uses the natural logarithm. The paper gives no default for ``k``; the default ``num_clusters=10`` is a choice of this implementation. The practical variant of Section 4.1 (Algorithm 3) is not implemented.

    Args:
        num_clusters (int): The number of clusters k of the paper. The model opens more centers than k by design (Default=10).
        max_centers (int): The largest number of centers that the model keeps. It must be greater than ``num_clusters``. When it is reached, a new center replaces the oldest one (Default=100).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the decisions to open a center. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import OnlineKMeans
        >>> rng = np.random.default_rng(0)
        >>> model = OnlineKMeans(num_clusters=4, max_centers=20, random_state=0)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(40, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        num_clusters: int = 10,
        max_centers: int = 100,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        if max_centers <= num_clusters:
            # The first num_clusters + 1 distinct instances must fit before the facility cost is set.
            raise ValueError(
                f"max_centers ({max_centers}) must be greater than num_clusters ({num_clusters})."
            )
        self.num_clusters = num_clusters
        self.max_centers = max_centers
        self.random_state = random_state
        self._rng: np.random.RandomState | None = (
            None if random_state is None else check_random_state(random_state)
        )
        self._centers: NDArray[np.float64] | None = None
        self._num_added = 0
        self._py_num_centers = 0
        self._py_num_seen = 0
        self._py_facility_cost = 0.0
        self._py_num_opened = 0
        self._rust_engine = (
            _kernels.OnlineKMeansEngine(
                num_clusters=int(num_clusters),
                max_centers=int(max_centers),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.OnlineKMeansEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    @property
    def num_centers_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_centers)
        return self._py_num_centers

    @num_centers_.setter
    def num_centers_(self, value: int) -> None:
        self._py_num_centers = value

    @property
    def num_seen_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_seen)
        return self._py_num_seen

    @num_seen_.setter
    def num_seen_(self, value: int) -> None:
        self._py_num_seen = value

    @property
    def facility_cost_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.facility_cost)
        return self._py_facility_cost

    @facility_cost_.setter
    def facility_cost_(self, value: float) -> None:
        self._py_facility_cost = value

    @property
    def num_opened_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_opened)
        return self._py_num_opened

    @num_opened_.setter
    def num_opened_(self, value: int) -> None:
        self._py_num_opened = value

    def _sync_from_rust(self) -> None:
        if self._rust_engine is not None:
            self._py_num_centers = int(self._rust_engine.num_centers)
            self._py_num_seen = int(self._rust_engine.num_seen)
            self._py_facility_cost = float(self._rust_engine.facility_cost)
            self._py_num_opened = int(self._rust_engine.num_opened)

    def _ensure_rng_synced(self) -> None:
        if self._rust_engine is not None and not self._rng_synced:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(None))
            self._rng_synced = True

    def _squared_distances(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._centers is None:
            raise RuntimeError(_UNINITIALIZED_CENTERS_ERROR)
        distances: NDArray[np.float64] = ((self._centers[: self._py_num_centers] - X) ** 2).sum(
            axis=1
        )
        return distances

    def _add_center(self, X: NDArray[np.float64]) -> None:
        if self._centers is None:
            raise RuntimeError(_UNINITIALIZED_CENTERS_ERROR)
        # The centers form a ring buffer, so a new center overwrites the oldest one once it is full.
        self._centers[self._num_added % self.max_centers] = X
        self._num_added += 1
        self._py_num_centers = min(self._num_added, self.max_centers)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> OnlineKMeans:
        """Updates the centers with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            self._ensure_rng_synced()
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            if not _kernels._verify_active:
                return self
        X = np.asarray(X, dtype=np.float64)
        if self._centers is None:
            self._centers = np.empty((self.max_centers, X.shape[0]))
            self._add_center(X)
            return self

        nearest = self._squared_distances(X).min()

        # The first num_clusters + 1 distinct instances are the initial centers.
        if self._py_num_centers <= self.num_clusters:
            if nearest > 0.0:
                self._add_center(X)
                if self._py_num_centers == self.num_clusters + 1:
                    self._init_facility_cost()
            return self

        self._py_num_seen += 1
        rng = self._rng if self._rng is not None else check_random_state(None)
        # The draw is below 1, so this opens a center with probability min(nearest / f, 1).
        if rng.random_sample() < nearest / self._py_facility_cost:
            self._add_center(X)
            self._py_num_opened += 1
            if self._py_num_opened >= 3 * self.num_clusters * (1 + np.log(self._py_num_seen)):
                self._py_num_opened = 0
                self._py_facility_cost *= 2.0

        return self

    def _init_facility_cost(self) -> None:
        if self._centers is None:
            raise RuntimeError(_UNINITIALIZED_CENTERS_ERROR)
        initial = self._centers[: self._py_num_centers]
        # (num_clusters + 1, num_clusters + 1) squared distances between the initial centers.
        squared = ((initial[:, None, :] - initial[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(squared, np.inf)
        self._py_facility_cost = float(squared.min()) / 2.0 / self.num_clusters
        self._py_num_seen = self.num_clusters + 1

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The squared Euclidean distance of the instance to the nearest center.
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
            if not _kernels._verify_active:
                return s_rs
        else:
            s_rs = None

        s_py = (
            0.0
            if self._py_num_centers == 0
            else float(self._squared_distances(np.asarray(X, dtype=np.float64)).min())
        )
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-8, f"OnlineKMeans verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            self._ensure_rng_synced()
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def fit_score(
        self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None
    ) -> NDArray[np.float64]:
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            self._ensure_rng_synced()
            if arr.dtype == np.float32:
                out = self._rust_engine.fit_score_batch_f32(arr)
            else:
                out = self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64))
            self._sync_from_rust()
            return np.asarray(out, dtype=np.float64)
        return super().fit_score(X, y)
