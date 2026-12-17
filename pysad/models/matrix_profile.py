from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _int_at_least, check_univariate


class MatrixProfile(BaseModel):
    """Scores each value of a univariate stream with the matrix profile value of the subsequence that ends at it, as STAMPI computes it :cite:`yeh2016matrix`.

    The subsequence of the last ``window_length`` values, which ends with the scored value, gets the z-normalized Euclidean distance to its nearest neighbor among the earlier subsequences. This is the new matrix profile entry that STAMPI appends for each arriving value. A high distance means that the shape is unlike any earlier shape, a time series discord, even if each value is normal. As in the paper, the distance ignores the trivial matches, the subsequences that start at most ``ceil(window_length / 2)`` values before it. This model is univariate: each instance must hold exactly one value, and an instance with more raises `ValueError`.

    Deviations from the paper:

    - STAMPI keeps the whole stream. This model keeps only the last ``history_size`` values, so it compares the new subsequence only with the earlier subsequences that lie within those values and the scored value. This is the ``egress`` mode of the STUMPY ``stumpi`` class.
    - STAMPI also lowers the profile entries of earlier subsequences when the new subsequence is closer to them. The score of each value is fixed when it arrives, so this model does not keep the earlier entries.
    - The paper computes the distance profile with MASS, an FFT. This model computes the same dot products directly, which costs ``O(history_size * window_length)`` for each value.
    - The paper does not define the distance for a constant subsequence. As in STUMPY, the distance between two constant subsequences is 0, and the distance between a constant subsequence and another subsequence is ``sqrt(window_length)``.

    The score is 0 until the model has at least one earlier subsequence outside the trivial-match zone, that is, for the first ``window_length + ceil(window_length / 2)`` values.

    Args:
        window_length (int): The subsequence length ``m``. Must be at least 2.
        history_size (int): The number of most recent values that the model keeps. Must be at least ``window_length + ceil(window_length / 2)`` (Default=1000).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import MatrixProfile
        >>> pattern = np.tile([0.0, 1.0, 0.0, -1.0], 6).reshape(-1, 1)
        >>> model = MatrixProfile(window_length=4, history_size=24)
        >>> _ = model.fit_score(pattern)
        >>> model.score_partial(np.array([5.0])) > model.score_partial(np.array([0.0]))
        True
    """

    def __init__(self, window_length: int, history_size: int = 1000) -> None:
        self.window_length = _int_at_least(window_length, "window_length", 2)
        self.exclusion_zone = math.ceil(self.window_length / 2)
        self.history_size = _int_at_least(
            value=history_size,
            name="history_size",
            minimum=self.window_length + self.exclusion_zone,
        )

        self._py_values: NDArray[np.float64] = np.zeros(self.history_size)
        self._py_num_values = 0
        self._rust_engine = (
            _kernels.MatrixProfileEngine(
                window_length=int(self.window_length),
                history_size=int(self.history_size),
            )
            if _kernels.should_use_rust(None, _kernels.MatrixProfileEngine)
            else None
        )

    @property
    def values_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr: NDArray[np.float64] = np.asarray(self._rust_engine.values(), dtype=np.float64)
            return arr
        return self._py_values

    @values_.setter
    def values_(self, value: NDArray[np.float64]) -> None:
        self._py_values = value

    @property
    def num_values_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.num_values)
        return self._py_num_values

    @num_values_.setter
    def num_values_(self, value: int) -> None:
        self._py_num_values = int(value)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> MatrixProfile:
        """Appends the next value to the history and drops the oldest value once the history is full.

        Args:
            X (float or np.float64 array): The instance to fit, holding exactly one value (e.g. a scalar or an array of shape (1,)).
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.

        Raises:
            ValueError: If `X` does not hold exactly one value.
        """
        value = check_univariate(X, "MatrixProfile")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(value)
            if not _kernels._verify_active:
                return self

        if self._py_num_values < self.history_size:
            self._py_values[self._py_num_values] = value
            self._py_num_values += 1
        else:
            self._py_values[:-1] = self._py_values[1:]
            self._py_values[-1] = value

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the subsequence of the last ``window_length - 1`` fitted values followed by `X`. This method does not change the model.

        Args:
            X (float or np.float64 array): The instance to score, holding exactly one value (e.g. a scalar or an array of shape (1,)). Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The z-normalized Euclidean distance from the subsequence to its nearest earlier neighbor.

        Raises:
            ValueError: If `X` does not hold exactly one value.
        """
        value = check_univariate(X, "MatrixProfile")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(value))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_scalar_py(value)
            assert abs(s_rs - s_py) <= 1e-10, f"MatrixProfile verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return self._score_scalar_py(value)

    def _score_scalar_py(self, value: float) -> float:
        m = self.window_length
        # The earlier subsequences end before the trivial-match zone of the new one.
        num_neighbors = self._py_num_values + 1 - m - self.exclusion_zone
        if num_neighbors <= 0:
            return 0.0

        values = np.append(self._py_values[: self._py_num_values], value)
        return _nearest_distance(series=values[: num_neighbors + m - 1], query=values[-m:])

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one value in prequential order."""
        value = check_univariate(X, "MatrixProfile")
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(value))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> MatrixProfile:
        """Fits a univariate batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a univariate batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)), dtype=np.float64
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a univariate batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)


def _nearest_distance(series: NDArray[np.float64], query: NDArray[np.float64]) -> float:
    """Returns the smallest z-normalized Euclidean distance from `query` to a subsequence of `series` of the same length.

    As in STUMPY, the distance between two constant subsequences is 0, and the distance between a constant subsequence and another subsequence is ``sqrt(len(query))``.
    """
    m = query.size
    neighbors = sliding_window_view(series, m)  # (num_neighbors, m)

    stds = neighbors.std(axis=1)
    query_std = query.std()
    constant = (neighbors.max(axis=1) == neighbors.min(axis=1)) | (stds == 0.0)
    query_constant = (query.max() == query.min()) | (query_std == 0.0)
    # The centered query sums to 0, so its dot product with a subsequence equals the dot product
    # of both centered. Shifting the series by the query mean avoids the cancellation of
    # sum(x * y) - m * mean(x) * mean(y) when the values are far from 0.
    query_mean = query.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.correlate(series - query_mean, query - query_mean) / (
            m * stds * query_std
        )
    correlations = np.where(np.isfinite(correlations), correlations, 0.0)
    squared = 2 * m * (1 - np.minimum(correlations, 1.0))
    squared = np.where(constant | query_constant, m, squared)
    squared[constant & query_constant] = 0.0

    return math.sqrt(squared.min())
