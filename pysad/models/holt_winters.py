from __future__ import annotations

from collections import deque
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float, _int_at_least, check_univariate

# The width of the moving average that smooths the seasonal coefficients and deviations within a
# period, as a fraction of the period.
SMOOTHING_WINDOW = 0.05


def _smooth(values: NDArray[np.float64], offset: int) -> NDArray[np.float64]:
    """The circular, centered, equal-weight moving average of ``values`` over ``2 * offset + 1`` points."""
    padded = np.concatenate((values[-offset:], values, values[:offset]))  # (period + 2 * offset,)
    return np.convolve(padded, np.full(2 * offset + 1, 1.0 / (2 * offset + 1)), mode="valid")


class HoltWinters(BaseModel):
    """Detects aberrant behavior in a seasonal univariate stream with Holt-Winters forecasting, a confidence band of seasonal deviations and a moving window of violations :cite:`brutlag2000aberrant`.

    Holt-Winters forecasting splits the series into a baseline ``a``, a linear trend ``b`` and a seasonal coefficient ``c`` for each of the ``period`` points of the seasonal cycle. Each value ``y_t`` updates them with exponential smoothing:

    - ``a_t = alpha (y_t - c_{t-m}) + (1 - alpha)(a_{t-1} + b_{t-1})``
    - ``b_t = beta (a_t - a_{t-1}) + (1 - beta) b_{t-1}``
    - ``c_t = gamma (y_t - a_t) + (1 - gamma) c_{t-m}``

    The forecast of ``y_t`` is ``y_hat_t = a_{t-1} + b_{t-1} + c_{t-m}``, where ``m`` is the period. The predicted deviation ``d_t = gamma |y_t - y_hat_t| + (1 - gamma) d_{t-m}`` measures the variability at each point of the cycle. A value is a violation if it falls outside the confidence band ``(y_hat_t - delta d_{t-m}, y_hat_t + delta d_{t-m})``. A failure is at least ``threshold`` violations among the last ``window_size`` values.

    The score of a value is the number of violations among the last ``window_size`` values, the value included, if they make a failure, else 0.0. Higher scores are more anomalous. With ``threshold=1``, the score is the number of violations in the window.

    The model starts cold, as RRDtool does in the paper. The baseline is the first value and the trend is 0. During the first period, the seasonal coefficient of each point is the value minus the first value, and the baseline and the trend do not change. During the second period, the model starts to forecast, and the first error at each point of the cycle is its deviation. The model finds violations from the third period on, so the score is 0.0 for the first ``2 * period`` values. At the end of each period, an equal-weight moving average over ``2 * floor(0.025 * period) + 1`` points of the cycle smooths the seasonal coefficients and the deviations, as the paper does with a window of ``0.05 * period``. There is no smoothing for a period below 40.

    The implementation differs from the paper as follows:

    - The band is symmetric, with one ``delta``. The paper also allows different factors above and below the forecast.
    - The paper does not say when the model smooths the seasonal cycle. This model smooths it at the end of each period. RRDtool also moves the mean of the seasonal coefficients into the baseline when it smooths them, which the paper does not describe and this model does not do.
    - The model rejects NaN values. The paper forecasts several steps ahead to fill missing values.
    - The paper does not give default parameters. The defaults ``alpha=0.1``, ``beta=0.0035`` and ``gamma=0.1`` are those of the paper's RRDtool example, for a daily period of 288 values. The defaults ``delta=2.0``, ``window_size=9`` and ``threshold=7`` are the RRDtool defaults that the paper gives.
    - A failure is at least ``threshold`` violations in the window, as in RRDtool. The paper's text says more than ``threshold`` violations.
    - The paper's failure is a binary indicator. This model returns the number of violations in the window for a failure, so that the scores rank failures.

    Args:
        period (int): The number of values ``m`` in one seasonal cycle.
        alpha (float): The adaptation parameter of the baseline, in ``(0, 1)`` (Default=0.1).
        beta (float): The adaptation parameter of the trend, in ``(0, 1)`` (Default=0.0035).
        gamma (float): The adaptation parameter of the seasonal coefficients and the deviations, in ``(0, 1)`` (Default=0.1).
        delta (float): The width of the confidence band in predicted deviations, greater than 0. The paper suggests values between 2 and 3 (Default=2.0).
        window_size (int): The number of recent values in which the model counts violations (Default=9).
        threshold (int): The number of violations in the window that makes a failure, at most ``window_size`` (Default=7).

    Attributes:
        intercept_ (float): The baseline ``a``, or None before the first value.
        slope_ (float): The linear trend ``b``.
        seasonal_ (np.float64 array of shape (period,)): The seasonal coefficient of each point of the cycle, NaN until the model sees the point.
        deviation_ (np.float64 array of shape (period,)): The predicted deviation of each point of the cycle, NaN until the model forecasts the point.

    Raises:
        ValueError: If ``alpha``, ``beta`` or ``gamma`` is not in ``(0, 1)``, ``delta`` is not greater than 0, ``period``, ``window_size`` or ``threshold`` is less than 1, or ``threshold`` is greater than ``window_size``.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import HoltWinters
        >>> series = np.tile(np.sin(np.linspace(0, 2 * np.pi, 8, endpoint=False)), 4).reshape(-1, 1)
        >>> model = HoltWinters(period=8, window_size=2, threshold=1)
        >>> _ = model.fit_score(series)
        >>> model.score_partial(np.array([10.0])) > model.score_partial(np.array([0.0]))
        True
    """

    _has_decision_rule: ClassVar[bool] = True

    def _decide_from_score(self, score: float) -> int:
        return 1 if score > 0.0 else 0

    def __init__(
        self,
        period: int,
        alpha: float = 0.1,
        beta: float = 0.0035,
        gamma: float = 0.1,
        delta: float = 2.0,
        window_size: int = 9,
        threshold: int = 7,
    ) -> None:
        self.period = _int_at_least(period, "period", 1)
        self.alpha = _finite_float(alpha, "alpha")
        self.beta = _finite_float(beta, "beta")
        self.gamma = _finite_float(gamma, "gamma")
        for name, value in (("alpha", self.alpha), ("beta", self.beta), ("gamma", self.gamma)):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}.")
        self.delta = _finite_float(delta, "delta")
        if self.delta <= 0.0:
            raise ValueError(f"delta must be greater than 0, got {self.delta}.")
        self.window_size = _int_at_least(window_size, "window_size", 1)
        self.threshold = _int_at_least(threshold, "threshold", 1)
        if self.threshold > self.window_size:
            raise ValueError(
                f"threshold must be at most window_size ({self.window_size}), got {self.threshold}."
            )

        self._py_intercept: float | None = None
        self._py_slope = 0.0
        self._py_seasonal: NDArray[np.float64] = np.full(self.period, np.nan)
        self._py_deviation: NDArray[np.float64] = np.full(self.period, np.nan)
        self._num_values = 0
        # Whether each of the last window_size - 1 values was a violation.
        self._violations: deque[bool] = deque(maxlen=self.window_size - 1)
        self._rust_engine = (
            _kernels.HoltWintersEngine(
                period=int(self.period),
                alpha=float(self.alpha),
                beta=float(self.beta),
                gamma=float(self.gamma),
                delta=float(self.delta),
                window_size=int(self.window_size),
                threshold=int(self.threshold),
            )
            if _kernels.should_use_rust(None, _kernels.HoltWintersEngine)
            else None
        )

    @property
    def intercept_(self) -> float | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            val = self._rust_engine.intercept
            return None if val is None else float(val)
        return self._py_intercept

    @intercept_.setter
    def intercept_(self, value: float | None) -> None:
        self._py_intercept = value

    @property
    def slope_(self) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.slope)
        return self._py_slope

    @slope_.setter
    def slope_(self, value: float) -> None:
        self._py_slope = float(value)

    @property
    def seasonal_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr: NDArray[np.float64] = np.asarray(self._rust_engine.seasonal(), dtype=np.float64)
            return arr
        return self._py_seasonal

    @seasonal_.setter
    def seasonal_(self, value: NDArray[np.float64]) -> None:
        self._py_seasonal = value

    @property
    def deviation_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr: NDArray[np.float64] = np.asarray(self._rust_engine.deviation(), dtype=np.float64)
            return arr
        return self._py_deviation

    @deviation_.setter
    def deviation_(self, value: NDArray[np.float64]) -> None:
        self._py_deviation = value

    def _forecast(self, x: float) -> tuple[float | None, bool]:
        """Returns the forecast of ``x``, None until the model forecasts, and whether ``x`` is a violation."""
        seasonal = self._py_seasonal[self._num_values % self.period]
        if self._py_intercept is None or np.isnan(seasonal):
            return None, False

        forecast = self._py_intercept + self._py_slope + seasonal
        deviation = self._py_deviation[self._num_values % self.period]
        # A NaN deviation, before the model forecasts this point once, makes no violation.
        return forecast, bool(abs(x - forecast) > self.delta * deviation)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> HoltWinters:
        """Updates the baseline, the trend, and the seasonal coefficient and deviation of the point of the cycle with the next value.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        x = check_univariate(X, "HoltWinters")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels._verify_active:
                return self
        return self._fit_scalar_py(x)

    def _fit_scalar_py(self, x: float) -> HoltWinters:
        if self._py_intercept is None:
            self._py_intercept = x
        forecast, violation = self._forecast(x)
        k = self._num_values % self.period
        if forecast is None:
            self._py_seasonal[k] = x - self._py_intercept
        else:
            previous = self._py_intercept
            self._py_intercept = self.alpha * (x - self._py_seasonal[k]) + (1.0 - self.alpha) * (
                previous + self._py_slope
            )
            self._py_slope = (
                self.beta * (self._py_intercept - previous) + (1.0 - self.beta) * self._py_slope
            )
            self._py_seasonal[k] = (
                self.gamma * (x - self._py_intercept) + (1.0 - self.gamma) * self._py_seasonal[k]
            )
            error = abs(x - forecast)
            if np.isnan(self._py_deviation[k]):
                self._py_deviation[k] = error
            else:
                self._py_deviation[k] = (
                    self.gamma * error + (1.0 - self.gamma) * self._py_deviation[k]
                )

        self._violations.append(violation)
        self._num_values += 1
        offset = int(SMOOTHING_WINDOW / 2 * self.period)
        if offset > 0 and self._num_values % self.period == 0:
            # The seasonal coefficients are all set after the first period, the deviations after the second.
            self._py_seasonal = _smooth(self._py_seasonal, offset)
            if not np.isnan(self._py_deviation).any():
                self._py_deviation = _smooth(self._py_deviation, offset)
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the next value with the failure rule over the last ``window_size`` values.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value. Higher scores represent more anomalous values.

        Returns:
            float: The number of violations among the last ``window_size`` values, ``X`` included, if it is at least ``threshold``, else 0.0.
        """
        x = check_univariate(X, "HoltWinters")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_scalar_py(x)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"HoltWinters verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_scalar_py(x)

    def _score_scalar_py(self, x: float) -> float:
        _, violation = self._forecast(x)
        num_violations = sum(self._violations) + violation
        return float(num_violations) if num_violations >= self.threshold else 0.0

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one value in prequential order."""
        x = check_univariate(X, "HoltWinters")
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(x))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> HoltWinters:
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
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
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
