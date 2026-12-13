from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _int_at_least, check_univariate


class FluxEV(BaseModel):
    """Streaming fluctuation detection with extreme-value thresholds :cite:`li2021fluxev`.

    FluxEV predicts each value with the weighted EWMA in Equation (1).
    It measures the increase in error standard deviation, then subtracts the largest fluctuation from nearby past periods.
    Equations (3)-(7) define these two smoothing steps.
    The score is the resulting nonnegative fluctuation S, before learning the value.
    Higher scores indicate larger unexpected fluctuations.

    With periodic smoothing, the first ``2 * window_size + drift + period * (num_periods - 1)`` values score zero.
    If ``period=None``, the model skips periodic smoothing and returns the local fluctuation.
    In this mode, the first ``2 * window_size`` values score zero.
    The next ``calibration_size`` fluctuations set the initial 98th percentile threshold.
    Equations (9)-(11) set ``threshold_`` from peak moments and ``risk``.
    After calibration, a score above ``threshold_`` indicates an anomaly.
    Algorithm 3 excludes anomalies from peak updates and from the periodic fluctuation windows.
    It still uses their raw values and prediction errors in later predictions and local smoothing.
    Until calibration ends, ``threshold_`` is infinity.

    Differences from the paper and reference implementation:

    - The paper returns binary labels. This model returns S and exposes the decision threshold as ``threshold_``.
    - Fixed windows and running peak moments replace full histories and the growing peak list. These preserve the equations with bounded memory.
    - The authors' code uses recursive EWMA. This model uses the normalized finite-window weights in Equation (1).
    - The initial percentile uses linear interpolation. The authors' code selects a sorted observation instead.
    - With fewer than two peaks or zero peak variance, the model uses the exponential limit with scale equal to the peak mean.
    - If the peak fraction falls below ``risk``, the decision threshold stays at the initial threshold.
    - With no peaks, the initial threshold remains the decision threshold. The paper does not define these degenerate cases.
    - This model accepts complete, equally spaced values. It does not perform the paper's offline missing-value filling.
    - If every past periodic fluctuation is an anomaly, the periodic baseline is zero.
    - The default period is 24 points. Callers must set it to match their stream.
    - If ``period=None``, the model omits the periodic step in Equations (6)-(7). It ignores ``num_periods`` and ``drift``.

    The authors publish code at https://github.com/jlidw/FluxEV without a repository license.
    Its SPOT module declares GPLv3. This implementation follows the paper and does not copy that code.
    With periodic smoothing, memory costs O(window_size + period * num_periods + calibration_size).
    After calibration, each call costs O(window_size + num_periods * (2 * drift + 1)), independent of stream length.
    Without periodic smoothing, memory costs O(window_size + calibration_size), and each call after calibration costs O(window_size).

    Args:
        window_size (int): Prediction and local smoothing window s (Default=10).
        period (int or None): Number of points per period l. It must exceed ``drift``. None skips periodic smoothing (Default=24).
        num_periods (int): Periodic window p, including the current period. If ``period`` is an integer, it must be at least two. Otherwise, the model ignores it (Default=7).
        drift (int): Half-width d of each past period's neighborhood. If ``period=None``, the model ignores it (Default=2).
        calibration_size (int): Number k of initial smoothed fluctuations for threshold calibration (Default=1000).
        alpha (float): EWMA weight in (0, 1] (Default=0.2).
        risk (float): Tail probability q in (0, 0.02) (Default=0.001).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import FluxEV
        >>> model = FluxEV(window_size=2, period=None, calibration_size=2)
        >>> for x in [1.0, 1.0, 1.0, 1.0, 1.0, 5.0]:
        ...     score = model.fit_score_partial(np.array([x]))
        ...     print(round(score, 4))
        0.0
        0.0
        0.0
        0.0
        0.0
        1.8856
    """

    _has_decision_rule: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 10,
        period: int | None = 24,
        num_periods: int = 7,
        drift: int = 2,
        calibration_size: int = 1000,
        alpha: float = 0.2,
        risk: float = 0.001,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if period is not None and (num_periods < 2 or not 0 <= drift < period):
            raise ValueError("num_periods must be at least 2 and 0 <= drift < period.")
        if not 0 < alpha <= 1 or not 0 < risk < 0.02:
            raise ValueError("alpha must be in (0, 1] and risk must be in (0, 0.02).")
        self.window_size = window_size
        self.period = period
        self.num_periods = num_periods
        self.drift = drift
        self.calibration_size = _int_at_least(calibration_size, "calibration_size", 1)
        self.alpha = alpha
        self.risk = risk
        weights = (1 - alpha) ** np.arange(window_size - 1, -1, -1, dtype=float)
        self._weights = weights / weights.sum()
        self._values: deque[float] = deque(maxlen=window_size)
        self._errors: deque[float] = deque(maxlen=window_size)
        self._fluctuations = np.empty(0)
        self._lags = np.empty(0, dtype=int)
        self._warmup = 2 * window_size
        if period is not None:
            self._fluctuations = np.full(period * (num_periods - 1) + drift, np.nan)
            # Each row selects one past period and its drift neighborhood.
            self._lags = (
                np.arange(1, num_periods)[:, None] * period + np.arange(-drift, drift + 1)
            ).ravel()
            self._warmup += self._fluctuations.size
        self._calibration: list[float] = []
        self._count = 0
        self._num_normal = 0
        self._num_peaks = 0
        self._peak_mean = 0.0
        self._peak_m2 = 0.0
        self._initial_threshold = 0.0
        self._py_threshold = math.inf
        self._rust_engine = (
            _kernels.FluxEvEngine(
                window_size=int(window_size),
                period=None if period is None else int(period),
                num_periods=int(num_periods),
                drift=int(drift),
                calibration_size=int(self.calibration_size),
                alpha=float(alpha),
                risk=float(risk),
            )
            if _kernels.should_use_rust(None, _kernels.FluxEvEngine)
            else None
        )

    @property
    def threshold_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.threshold)
        return self._py_threshold

    @threshold_.setter
    def threshold_(self, value: float) -> None:
        self._py_threshold = value

    def _features(self, x: float) -> tuple[float, float, float]:
        if self._count < self.window_size:
            return 0.0, 0.0, 0.0
        error = x - float(np.dot(self._values, self._weights))
        if self._count < 2 * self.window_size:
            return error, 0.0, 0.0
        errors = np.asarray(self._errors)
        fluctuation = max(float(np.append(errors, error).std() - errors.std()), 0.0)
        if self._count < self._warmup:
            return error, fluctuation, 0.0
        if self.period is None:
            return error, fluctuation, fluctuation
        slots = (self._count - self._lags) % self._fluctuations.size
        baseline = float(np.fmax.reduce(self._fluctuations[slots], initial=0.0))
        return error, fluctuation, max(fluctuation - baseline, 0.0)

    def _add_peak(self, peak: float) -> None:
        self._num_peaks += 1
        delta = peak - self._peak_mean
        self._peak_mean += delta / self._num_peaks
        self._peak_m2 += delta * (peak - self._peak_mean)

    def _update_threshold(self) -> None:
        self.threshold_ = self._initial_threshold
        if not self._num_peaks:
            return
        mean = self._peak_mean
        variance = self._peak_m2 / (self._num_peaks - 1) if self._num_peaks > 1 else 0.0
        shape, scale = 0.0, mean
        if variance > 0:
            ratio = mean * mean / variance
            shape = (1 - ratio) / 2
            scale = mean * (1 + ratio) / 2
        log_ratio = math.log(self._num_normal * self.risk / self._num_peaks)
        if log_ratio >= 0:
            return
        if abs(shape) < 1e-8:
            excess = -scale * log_ratio
        else:
            excess = scale * math.expm1(-shape * log_ratio) / shape
        self.threshold_ += max(excess, 0.0)

    def _fit_threshold(self, score: float) -> None:
        """Calibrates the threshold, then learns from scores at or below it."""
        if self._count < self._warmup:
            return
        if self._num_normal == 0:
            self._calibration.append(score)
            if len(self._calibration) < self.calibration_size:
                return
            self._initial_threshold = float(np.quantile(self._calibration, 0.98))
            self._num_normal = self.calibration_size
            for value in self._calibration:
                if value > self._initial_threshold:
                    self._add_peak(value - self._initial_threshold)
            self._calibration.clear()
            self._update_threshold()
            return
        if score > self.threshold_:
            return
        self._num_normal += 1
        if score > self._initial_threshold:
            self._add_peak(score - self._initial_threshold)
            self._update_threshold()

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> FluxEV:
        """Updates the windows and threshold with one value.

        Args:
            X (np.ndarray): One value with shape (1,).
            y (int or None): Ignored label (Default=None).

        Returns:
            FluxEV: The model itself.
        """
        x = check_univariate(X, "FluxEV")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels.is_verify_mode():
                return self

        error, fluctuation, score = self._features(x)
        alarm = score > self._py_threshold
        self._fit_threshold(score)
        self._values.append(x)
        if self._count >= self.window_size:
            self._errors.append(error)
        if self.period is not None and self._count >= 2 * self.window_size:
            self._fluctuations[self._count % self._fluctuations.size] = (
                math.nan if alarm else fluctuation
            )
        self._count += 1
        return self

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        x = check_univariate(X, "FluxEV")
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_score_scalar(x))
        return super().fit_score_partial(X, y)

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Returns the smoothed fluctuation without changing the model.

        Args:
            X (np.ndarray): One value with shape (1,).

        Returns:
            float: The nonnegative fluctuation S, or zero during the smoothing warmup.
            Higher scores represent more anomalous instances. A threshold
            :math:`S_{\\text{th}}` is used for binary decision classification
            via :meth:`_decide_from_score`.
        """
        x = check_univariate(X, "FluxEV")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels.is_verify_mode():
                return s_rs
            s_py = self._features(x)[2]
            assert abs(s_rs - s_py) <= 1e-10, f"FluxEV verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return self._features(x)[2]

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
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)

    def _decide_from_score(self, score: float) -> int:
        return 1 if score > self.threshold_ else 0
