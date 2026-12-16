from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.models._window import _fit_window_point, _RadiusCalibrator
from pysad.utils.window import RingBuffer


class ThreshLEAP(BaseModel):
    """Distance-threshold outlier detection with the lifespan-aware probing operation (Thresh_LEAP) :cite:`cao2014scalable`.

    An instance in the window of length `window_size` is a neighbor of the scored instance if their distance is not greater than `max_radius` (R). By Definition 1 of the paper, an instance is an outlier if it has fewer than k neighbors, where k is ``num_neighbors``. Thus k neighbors are the minimal evidence that proves an inlier (MESI). The LEAP operation of the paper (Algorithm 2) follows two principles. Minimal probing tests the window instances one by one and stops as soon as it finds k neighbors, instead of a full range query. Lifespan-aware prioritization tests the instances that expire last first: the succeeding instances, and then the preceding slides from the newest to the oldest.

    Each instance gets its score when it arrives, so the slide holds one instance, and no succeeding instance exists yet. The probe tests the window from the newest to the oldest instance and stops when it finds k neighbors. The score is 1 - min(n, k) / k, where n is the number of neighbors that the probe finds. Thus the score is above 0 exactly when the arriving instance is an outlier of the paper, and an outlier with fewer neighbors gets a higher score. Every inlier gets the score 0, because the probe stops at k neighbors and does not count the others. The probe tests the instances in blocks, with k instances in the first block and twice as many in each next block, so it tests at most about twice as many instances as the probe of the paper. The paper keeps the neighbor count of each probed slide, a triggered list for each slide, and probes an instance again when its evidence expires. These steps only update the outlier status of instances that already got their score, so this method does not use them.

    Until the window holds k instances, every instance is an outlier, as in Definition 1. An instance scored against an empty window gets the maximum score of 1. The paper sets the radius for each query. If ``max_radius`` is None, the radius comes from the first ``calibration_size`` instances, as in :class:`~pysad.models.ExactStorm`.

    Args:
        window_size (int): The number of instances in the window to score (Default=10000).
        max_radius (float or None): Maximum radius for the near instance selection. If None, the method sets it from the first instances (Default=None).
        num_neighbors (int): The number of neighbors k that proves an inlier (Default=50).
        calibration_size (int): The number of first instances that set the radius when ``max_radius`` is None (Default=256).
        outlier_fraction (float): The fraction of the first instances with no neighbor in the radius, when ``max_radius`` is None (Default=0.05).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import ThreshLEAP
        >>> rng = np.random.default_rng(0)
        >>> model = ThreshLEAP(window_size=30, max_radius=1.5, num_neighbors=5)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(30, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 10000,
        max_radius: float | None = None,
        num_neighbors: int = 50,
        calibration_size: int = 256,
        outlier_fraction: float = 0.05,
    ) -> None:
        self.window_size = window_size
        self.max_radius = max_radius
        self.num_neighbors = num_neighbors
        self.calibration_size = calibration_size
        self.outlier_fraction = outlier_fraction
        self._py_radius: float | None = max_radius
        self._calibrator = _RadiusCalibrator(max_radius, calibration_size, outlier_fraction)
        self._buffer = RingBuffer(window_size)
        self._rust_engine = (
            _kernels.ThreshLeapEngine(
                window_size=int(window_size),
                max_radius=None if max_radius is None else float(max_radius),
                num_neighbors=int(num_neighbors),
                calibration_size=int(calibration_size),
                outlier_fraction=float(outlier_fraction),
            )
            if _kernels.should_use_rust(None, _kernels.ThreshLeapEngine)
            else None
        )

    @property
    def radius_(self) -> float | None:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            r = self._rust_engine.radius
            return None if r is None else float(r)
        return self._py_radius

    @radius_.setter
    def radius_(self, value: float | None) -> None:
        self._py_radius = value

    def _sync_from_rust(self) -> None:
        if self._rust_engine is not None:
            self._py_radius = self._rust_engine.radius

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> ThreshLEAP:
        """Updates the model with the next instance. The oldest instance of a full window expires.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            if not _kernels._verify_active:
                return self
        self._py_radius = _fit_window_point(self._buffer, self._calibrator, self._py_radius, X)

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance as if it arrived, without adding it to the window.

        When the instance arrives, the oldest instance of a full window expires, so the instance is scored against the `window_size - 1` most recent instances. This gives the same score as `fit_score_partial`.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
            if not _kernels._verify_active:
                return s_rs
        else:
            s_rs = None

        if self._py_radius is None:
            s_py = 1.0
        else:
            X = np.asarray(X, dtype=np.float64)
            k = self.num_neighbors
            buf = self._buffer
            num_window = buf.count - (buf.count == self.window_size)  # The oldest one expires.
            found = 0
            start, size = 0, k
            while found < k and start < num_window:
                stop = min(start + size, num_window)
                slots = (
                    buf.next_slot - 1 - np.arange(start, stop)
                ) % self.window_size  # newest first
                found += int(
                    (np.linalg.norm(buf.points[slots] - X, axis=1) <= self._py_radius).sum()
                )
                start, size = stop, 2 * size

            s_py = 1.0 - min(found, k) / k

        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"ThreshLEAP verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def fit_score(
        self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None
    ) -> NDArray[np.float64]:
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if arr.dtype == np.float32:
                out = self._rust_engine.fit_score_batch_f32(arr)
            else:
                out = self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64))
            self._sync_from_rust()
            return np.asarray(out, dtype=np.float64)
        return super().fit_score(X, y)
