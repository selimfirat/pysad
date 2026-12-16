from __future__ import annotations

from typing import ClassVar

import numpy as np
import scipy
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.models._window import _fit_window_point, _RadiusCalibrator
from pysad.utils.window import RingBuffer


class ExactStorm(BaseModel):
    """Scores each instance by the fraction of instances in a sliding window that are not its neighbors (Exact-STORM) :cite:`angiulli2007detecting`.

    Following the paper, an instance in the window of length `window_size` is a neighbor of the scored instance if their distance is not greater than `max_radius`, and the scored instance is never its own neighbor. In the paper, an instance is an outlier if it has fewer than k neighbors. This method assigns an anomaly score that is the fraction of window instances that are not neighbors of the scored instance, so instances with fewer neighbors get higher scores. An instance scored against an empty window has no neighbors and gets the maximum score of 1. This method does not use the fixed k of the paper. A score capped at k gives every instance with at least k neighbors the same score of 0, so it cannot rank most of the stream. Until the window is full, the fraction uses the instances that the window holds so far. A later instance cannot change the score of an earlier one, because each instance gets its score once, when it arrives.

    The paper sets the radius for each dataset, so that a few percent of the window are outliers. If ``max_radius`` is None, this method sets the radius in the same way from the first ``calibration_size`` instances. The radius is the ``1 - outlier_fraction`` quantile of the distance from each of these instances to its nearest other instance. Thus an ``outlier_fraction`` of them have no neighbor. This is the outlier rule of the paper with k = 1. The paper uses k = 0.003 times the window size, which is about 1 for 256 instances. Each instance is scored with the radius from the instances before it, so the radius changes until ``calibration_size`` instances arrive. Then it stays fixed. Until two instances arrive, there is no radius, and the score is 1.

    Args:
        window_size (int): The number of instances in the window to score (Default=10000).
        max_radius (float or None): Maximum radius for the near instance selection. If None, the method sets it from the first instances (Default=None).
        calibration_size (int): The number of first instances that set the radius when ``max_radius`` is None (Default=256).
        outlier_fraction (float): The fraction of the first instances with no neighbor in the radius, when ``max_radius`` is None (Default=0.05).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import ExactStorm
        >>> rng = np.random.default_rng(0)
        >>> model = ExactStorm(window_size=30, max_radius=1.5)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(30, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 10000,
        max_radius: float | None = None,
        calibration_size: int = 256,
        outlier_fraction: float = 0.05,
    ) -> None:
        self.window_size = window_size
        self.max_radius = max_radius
        self.calibration_size = calibration_size
        self.outlier_fraction = outlier_fraction
        self._buffer = RingBuffer(window_size)
        self._calibrator = _RadiusCalibrator(max_radius, calibration_size, outlier_fraction)
        self._py_radius: float | None = max_radius
        self._rust_engine = (
            _kernels.ExactStormEngine(
                window_size=int(window_size),
                max_radius=None if max_radius is None else float(max_radius),
                calibration_size=int(calibration_size),
                outlier_fraction=float(outlier_fraction),
            )
            if _kernels.should_use_rust(None, _kernels.ExactStormEngine)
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

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> ExactStorm:
        """Updates the model with the next instance by adding it to the window.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if _kernels._verify_active:
                self._py_radius = _fit_window_point(
                    self._buffer, self._calibrator, self._py_radius, X
                )
                assert self._rust_engine.radius == self._py_radius or (
                    self._rust_engine.radius is not None
                    and self._py_radius is not None
                    and abs(self._rust_engine.radius - self._py_radius) <= 1e-10
                )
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

        first, second, num_window = self._buffer.active_slices()
        if num_window == 0 or self._py_radius is None:
            s_py = 1.0
        else:
            query = np.asarray(X, dtype=np.float64).reshape(1, -1)  # (1, num_features)
            neighbors = (
                int((scipy.spatial.distance.cdist(first, query) <= self._py_radius).sum())
                if len(first) > 0
                else 0
            )
            if second is not None and len(second) > 0:
                neighbors += int(
                    (scipy.spatial.distance.cdist(second, query) <= self._py_radius).sum()
                )
            s_py = 1.0 - neighbors / num_window
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"ExactStorm verify mismatch: {s_rs} vs {s_py}"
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
