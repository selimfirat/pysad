from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel
from pysad.utils.validation import check_univariate
from pysad.utils.window import _median_and_mad_sorted


class MedianAbsoluteDeviation(BaseModel):
    """Scores each value of a univariate stream by its distance to the median of a sliding window, in units of the scaled median absolute deviation (MAD) of that window :cite:`hochenbaum2017automatic`.

    The model keeps the last ``window_size`` values. For each score it computes the median of the window and its MAD, ``median_i |x_i - median_j(x_j)|`` (Eq. 7 of the paper), and returns ``(x - median) / (b * MAD)``. If the MAD is 0, it divides by 1e-10 instead, so that a value off the median gets a large finite score. ``fit_score_partial`` scores the value before it adds the value to the window, while the paper's test includes the value in its batch.

    This is a streaming MAD score component, not the S-H-ESD method of the paper. It does not apply STL decomposition or generalized ESD. Use :class:`pysad.models.SeasonalHybridESD` for the modified STL plus median and MAD ESD detector of the paper.

    Args:
        window_size (int): Number of recent values to compute the median and the MAD on. It must be at least 1 (Default=500).
        absolute (bool): Whether to output score's absolute value (Default=True).
        b (float): Scale factor of the MAD. The default value ``1.4826`` is used for normally distributed data. See :cite:`hochenbaum2017automatic` for details (Default=1.4826).

    Raises:
        ValueError: If ``window_size`` is less than 1.
    """

    def __init__(self, window_size: int = 500, absolute: bool = True, b: float = 1.4826) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")

        self.window_size = window_size
        self.b = b
        self.absolute = absolute
        self.window: deque[float] = deque()
        self._sorted: list[float] = []
        self._rust_engine = (
            _kernels.MadEngine(window_size=int(window_size), absolute=bool(absolute), b=float(b))
            if _kernels.should_use_rust(None, _kernels.MadEngine)
            else None
        )

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> MedianAbsoluteDeviation:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (1,)): The instance to fit. This model is univariate.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        val = check_univariate(X, "MedianAbsoluteDeviation")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(val)
            if not _kernels.is_verify_mode():
                return self

        if len(self.window) == self.window_size:
            old = self.window.popleft()
            del self._sorted[bisect_left(self._sorted, old)]
        self.window.append(val)
        insort(self._sorted, val)

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (1,)): The instance to score. This model is univariate.

        Returns:
            float: The anomalousness score of the input instance. Higher scores represent
                more anomalous instances when ``absolute`` is ``True``; when ``absolute`` is
                ``False``, positive scores indicate the instance is above the median and negative
                scores indicate it is below, with higher absolute values indicating more
                anomalous behavior.
        """
        val = check_univariate(X, "MedianAbsoluteDeviation")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(val))
            if not _kernels.is_verify_mode():
                return s_rs
        else:
            s_rs = None

        if not self._sorted:  # there is no median before the first value
            s_py = 0.0
        else:
            median, mad = _median_and_mad_sorted(self._sorted)
            scale = self.b * mad
            # A window of equal values has a MAD of 0. The other values then score (x - median) / 1e-10.
            score = (val - median) / (scale if scale > 0 else 1e-10)
            s_py = float(abs(score) if self.absolute else score)
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"MAD verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        val = check_univariate(X, "MedianAbsoluteDeviation")
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_score_scalar(val))
        return super().fit_score_partial(X, y)

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.shape[1] == 1
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            if y is not None and len(X) != len(y):
                raise ValueError("X and y must have the same length.")
            if X.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(X), dtype=np.float64)
            arr = np.asarray(X, dtype=np.float64)
            return np.asarray(self._rust_engine.fit_score_batch(arr), dtype=np.float64)
        return super().fit_score(X, y)
