from __future__ import annotations

import math
from collections import deque
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.core.base_statistic import BaseStatistic
from pysad.statistics.basic import VarianceMeter
from pysad.statistics.running_statistic import RunningStatistic


class GaussianTailProbabilityCalibrator(BasePostprocessor):
    r"""Converts each score into a probability with the Gaussian tail function (Q-function) of the fitted scores :cite:`ahmad2017unsupervised`.

    The calibrator assumes that the scores follow a normal distribution. It implements the anomaly likelihood of Ahmad et al. (2017) (Eq. 4 & 5) as :math:`L_t = 1 - Q((\tilde{\mu}_t - \mu_t) / \sigma_t)`. Here :math:`\mu_t` and :math:`\sigma_t` are the mean and standard deviation of the last ``window_size`` scores (or all fitted scores when ``window_size`` is ``None``), and :math:`\tilde{\mu}_t` is the short-term average of the last ``short_window_size`` scores, where the score being transformed is the most recent one: it is averaged with the last ``short_window_size - 1`` fitted scores, so a score that was just fitted is counted once. Transforming a score never changes the state. ``fit_transform_partial`` fits the score first and then averages the short window as it is, so the streaming path also counts it once. The short-term average resists single-point noise spikes while responding to sustained score increases.

    When the fitted scores have zero variance, the calibrator returns the exact limit of the Gaussian tail as the standard deviation approaches zero: 1.0 if the short-term average is above the mean, 0.5 if it equals the mean, and 0.0 if it is below the mean.

    As for model scores, higher values indicate more anomalous behavior (for example, alerting above 0.95). Because :math:`L_t` evaluates the single-point Gaussian tail at the short-term average :math:`\tilde{\mu}_t` rather than at an individual score, a threshold :math:`\tau` does not yield a nominal false-alert rate of :math:`1 - \tau`. Averaging ``short_window_size`` scores lowers the variance of :math:`\tilde{\mu}_t` relative to :math:`\sigma_t`, so on i.i.d. normal scores with ``short_window_size > 1`` the empirical false-alert rate is much lower than :math:`1 - \tau`. When raw scores have an upper bound (such as non-positive scores from :class:`~pysad.models.HalfSpaceTrees`), the standardized score can also stay below high thresholds such as 0.99 or 0.995. Use :class:`ConformalProbabilityCalibrator` or :class:`SPOTProbabilityCalibrator` when a threshold needs to map directly to a nominal false-alert rate.

    Args:
        window_size (int or None): Length of the sliding window of recent scores used for the running mean and variance. If None, uses all fitted scores in O(1) memory (Default=8000).
        short_window_size (int): The size of the short-term window for the short-term average :math:`\tilde{\mu}_t` (Default=10).

    Raises:
        ValueError: If ``window_size`` is less than 1 or ``short_window_size`` is less than 1.
        TypeError: If ``score`` is not convertible to float.

    Examples:
        >>> from pysad.transform.probability_calibration import GaussianTailProbabilityCalibrator
        >>> cal = GaussianTailProbabilityCalibrator(short_window_size=1)
        >>> [round(float(cal.fit_transform_partial(x)), 4) for x in [0.1, 0.2, 0.1, 0.9]]
        [0.5, 0.8413, 0.2398, 0.9572]
    """

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "probability"

    def __init__(
        self,
        window_size: int | None = 8000,
        short_window_size: int = 10,
    ) -> None:
        if window_size is not None and window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        if short_window_size < 1:
            raise ValueError("short_window_size must be a positive integer.")

        self.window_size = window_size
        self.short_window_size = short_window_size

        if window_size is None:
            variance_meter = VarianceMeter()
            self.meter: BaseStatistic = variance_meter
            self._variance_meter = variance_meter
        else:
            running = RunningStatistic(VarianceMeter, window_size)
            self.meter = running
            self._variance_meter = cast(VarianceMeter, running.statistic)

        self.short_window: deque[float] = deque(maxlen=self.short_window_size)
        self._rust_engine = (
            _kernels.GaussianTailCalibratorEngine(
                window_size=window_size, short_window_size=short_window_size
            )
            if _kernels.should_use_rust(None, _kernels.GaussianTailCalibratorEngine)
            else None
        )

    def fit_partial(self, score: float) -> GaussianTailProbabilityCalibrator:
        """Fits particular (next) timestep's score to train the postprocessor.

        Args:
            score (float): Input score.

        Returns:
            object: self.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(score)
            if not _kernels.is_verify_mode():
                return self
        self.meter.update(score)
        self.short_window.append(score)

        return self

    def transform_partial(self, score: float) -> float:
        """Transforms given score.

        The score is the most recent score in the short-term average: it is averaged with the
        last ``short_window_size - 1`` fitted scores (or used on its own when
        ``short_window_size`` is 1), so transforming a score does not change the state.

        Args:
            score (float): Input score.

        Returns:
            float: One minus the Gaussian tail p-value of the score, or 0.0 before the first fit.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None:
            out_rs = float(self._rust_engine.transform_partial(score))
            if not _kernels.is_verify_mode():
                return out_rs
        else:
            out_rs = None

        if not self.short_window:
            out_py = 0.0
        else:
            if self.short_window_size == 1:
                short_mean = score
            else:
                prev = list(self.short_window)[-(self.short_window_size - 1) :]
                short_mean = (sum(prev) + score) / (len(prev) + 1)
            out_py = self._calibrate(short_mean)

        if out_rs is not None:
            assert abs(out_rs - out_py) <= 1e-10 or (math.isnan(out_rs) and math.isnan(out_py))
            return out_rs
        return out_py

    def fit_transform_partial(self, score: float) -> float:
        """Updates the postprocessor with the next score and transforms it.

        The score is counted once in the short-term average: it is fitted first, and the
        short-term average is then taken from the short window as it is.

        Args:
            score (float): Input score.

        Returns:
            float: One minus the Gaussian tail p-value of the score.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_transform_partial(score))
        self.fit_partial(score)
        window = list(self.short_window)[-self.short_window_size :]

        return self._calibrate(sum(window) / len(window))

    def fit(self, scores: NDArray[Any]) -> GaussianTailProbabilityCalibrator:
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
            and scores.dtype.kind in "fiu"
        ):
            self._rust_engine.fit_batch(np.asarray(scores, dtype=np.float64))
            return self
        return cast(GaussianTailProbabilityCalibrator, super().fit(scores))

    def transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Transforms a 1-D batch of scores against the current frozen Gaussian statistics."""
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
            and scores.dtype.kind in "fiu"
        ):
            return np.asarray(
                self._rust_engine.transform_batch(np.asarray(scores, dtype=np.float64)),
                dtype=np.float64,
            )
        arr = np.asarray(scores, dtype=np.float64)
        if arr.ndim != 1:
            return super().transform(scores)
        n = len(arr)
        if n == 0 or not self.short_window:
            return np.zeros(n, dtype=np.float64)
        if self.short_window_size == 1:
            short_means = arr
        else:
            prev = list(self.short_window)[-(self.short_window_size - 1) :]
            short_means = (sum(prev) + arr) / (len(prev) + 1)
        mean = self._variance_meter.mean
        var = self._variance_meter.get()
        if var <= 0:
            eq = np.isclose(short_means, mean, rtol=1e-15, atol=0.0)
            return np.where(eq, 0.5, np.where(short_means > mean, 1.0, 0.0))
        std = math.sqrt(var)
        zs = ((short_means - mean) / std) / math.sqrt(2)
        _erfc = math.erfc
        return 1.0 - 0.5 * np.fromiter((_erfc(z) for z in zs.tolist()), dtype=np.float64, count=n)

    def fit_transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
            and scores.dtype.kind in "fiu"
        ):
            return np.asarray(
                self._rust_engine.fit_transform_batch(np.asarray(scores, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_transform(scores)

    def _calibrate(self, short_mean: float) -> float:
        mean = self._variance_meter.mean
        var = self._variance_meter.get()
        if var <= 0:
            if math.isclose(short_mean, mean, rel_tol=1e-15, abs_tol=0.0):
                return 0.5
            return 1.0 if short_mean > mean else 0.0

        std = math.sqrt(var)

        return 1 - self._qfunction(short_mean, mean, std)

    def _qfunction(self, x: float, mean: float, std: float) -> float:
        """Given the normal distribution specified by the mean and standard deviation args, return the probability of getting samples > x.

        Implementation is adapted from https://github.com/ish-vlad/Conformal-Anomaly-Detection/blob/22769b8d3cede7fabd978a36cdd2853255e450ac/scripts/nab_module/nab/detectors/gaussian/windowedGaussian_detector.py.
        """
        z = (x - mean) / std
        return 0.5 * math.erfc(z / math.sqrt(2))
