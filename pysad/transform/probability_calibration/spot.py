from __future__ import annotations

import math
from collections import deque
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_postprocessor import BasePostprocessor


class SPOTProbabilityCalibrator(BasePostprocessor):
    r"""Converts each score into a probability with a Generalized Pareto tail that SPOT or DSPOT fits to the highest scores :cite:`siffer2017anomaly`.

    SPOT (Streaming Peaks-Over-Threshold) uses extreme value theory, so it makes no assumption about the distribution of the scores. It sets an initial threshold :math:`t` at the ``level`` quantile of the first ``num_init`` scores. The peaks are the scores above :math:`t`, minus :math:`t`. SPOT fits a Generalized Pareto distribution (GPD) with shape :math:`\gamma` and scale :math:`\sigma` to the peaks by maximum likelihood with Grimshaw's procedure (Section 3.4.2). The alarm threshold for the risk ``q`` is (Eq. 1)

    .. math::
        z_q = t + \frac{\sigma}{\gamma} \left( \left( \frac{q n}{N_t} \right)^{-\gamma} - 1 \right),

    where :math:`n` is the number of scores seen and :math:`N_t` is the number of peaks. A score above :math:`z_q` is an anomaly, and the calibrator does not learn from it (Algorithm 2). A score between :math:`t` and :math:`z_q` is a new peak, and the calibrator fits the GPD again.

    If ``depth`` is positive, the calibrator runs DSPOT (Algorithm 3) for streams with drift. DSPOT applies SPOT to the difference between each score and the mean of the last ``depth`` scores that are not anomalies. The first ``depth`` scores only fill this window.

    The paper defines thresholds, not probabilities. This calibrator returns one minus the tail probability :math:`\frac{N_t}{n} (1 + \gamma (x - t) / \sigma)^{-1/\gamma}` of the score :math:`x`, so a score at :math:`z_q` gets :math:`1 - q`, and higher values mean more anomalous. The tail model covers only the scores above :math:`t`, so the calibrator returns 0 for scores at or below :math:`t`, and for all scores before the initialization. ``threshold_`` gives :math:`z_q` on the scale of the raw scores, so you can also alert on ``score > calibrator.threshold_``.

    ``fit_transform_partial`` transforms each score with the state before the score, as in the paper, and then fits the score.

    Other deviations from the paper: The calibrator fits the GPD to the last ``max_peaks`` peaks, so that the memory and the cost of a fit stay bounded, but :math:`N_t` and :math:`n` count all peaks and scores. It finds the roots of Grimshaw's equation with a grid search and Brent's method instead of L-BFGS-B. If no initial score is above :math:`t`, :math:`z_q` is infinite until the first peak arrives.

    Args:
        q (float): The risk, i.e. the probability that a normal score is above the alarm threshold. Must be between 0 and 1 - ``level`` (Default=1e-4).
        num_init (int): The number of scores for the initialization (Default=1000).
        level (float): The quantile of the initial scores that sets the initial threshold :math:`t` (Default=0.98).
        depth (int): The number of recent scores for the moving average of DSPOT. 0 runs SPOT (Default=0).
        max_peaks (int): The maximum number of peaks that the GPD is fitted to (Default=1000).

    Raises:
        ValueError: If q is not between 0 and 1 - level.
        TypeError: If ``score`` is not convertible to float.

    Examples:
        >>> from pysad.transform.probability_calibration import SPOTProbabilityCalibrator
        >>> cal = SPOTProbabilityCalibrator(q=0.05, num_init=5, level=0.8)
        >>> [round(float(cal.fit_transform_partial(x)), 4) for x in [0.1, 0.2, 0.3, 0.4, 1.0, 2.0]]
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.9908]
    """

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "probability"

    def __init__(
        self,
        q: float = 1e-4,
        num_init: int = 1000,
        level: float = 0.98,
        depth: int = 0,
        max_peaks: int = 1000,
    ) -> None:
        if not 0 < q < 1 - level:
            raise ValueError("q must be between 0 and 1 - level.")

        self.q = q
        self.num_init = num_init
        self.level = level
        self.depth = depth
        self.max_peaks = max_peaks

        self.window_: deque[float] = deque(maxlen=depth)
        self.init_scores_: list[float] = []
        self._py_peaks: deque[float] = deque(maxlen=max_peaks)
        self._py_num_peaks = 0
        self._py_num_scores = 0
        self._py_t = math.inf
        self._py_z_q = math.inf
        self._py_gamma = 0.0
        self._py_sigma = 0.0
        use_rust = (
            num_init >= 1
            and depth >= 0
            and max_peaks >= 0
            and _kernels.should_use_rust(None, _kernels.SpotCalibratorEngine)
        )
        self._rust_engine = (
            _kernels.SpotCalibratorEngine(
                q=float(q),
                num_init=int(num_init),
                level=float(level),
                depth=int(depth),
                max_peaks=int(max_peaks),
            )
            if use_rust
            else None
        )

    @property
    def peaks_(self) -> deque[float] | list[float]:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return list(self._rust_engine.peaks_values())
        return self._py_peaks

    @peaks_.setter
    def peaks_(self, value: deque[float]) -> None:
        self._py_peaks = value

    @property
    def num_peaks_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_peaks)
        return int(self._py_num_peaks)

    @num_peaks_.setter
    def num_peaks_(self, value: int) -> None:
        self._py_num_peaks = value

    @property
    def num_scores_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_scores)
        return int(self._py_num_scores)

    @num_scores_.setter
    def num_scores_(self, value: int) -> None:
        self._py_num_scores = value

    @property
    def t_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.t)
        return float(self._py_t)

    @t_.setter
    def t_(self, value: float) -> None:
        self._py_t = value

    @property
    def z_q_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.z_q)
        return float(self._py_z_q)

    @z_q_.setter
    def z_q_(self, value: float) -> None:
        self._py_z_q = value

    @property
    def gamma_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.gamma)
        return float(self._py_gamma)

    @gamma_.setter
    def gamma_(self, value: float) -> None:
        self._py_gamma = value

    @property
    def sigma_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.sigma)
        return float(self._py_sigma)

    @sigma_.setter
    def sigma_(self, value: float) -> None:
        self._py_sigma = value

    @property
    def threshold_(self) -> float:
        """float: The alarm threshold :math:`z_q` on the scale of the raw scores."""
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.threshold)
        return self._py_z_q + self._baseline()

    def fit_partial(self, score: float) -> SPOTProbabilityCalibrator:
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

        if len(self.window_) < self.depth:
            self.window_.append(score)
            return self

        x = score - self._baseline()
        if self._py_t == math.inf:
            self.init_scores_.append(x)
            if len(self.init_scores_) == self.num_init:
                self._initialize()
        elif x > self._py_z_q:
            return self  # An anomaly does not update the calibrator.
        else:
            self._py_num_scores += 1
            if x > self._py_t:
                self._py_peaks.append(x - self._py_t)
                self._py_num_peaks += 1
                self._fit()

        self.window_.append(score)
        return self

    def transform_partial(self, score: float) -> float:
        """Transforms given score.

        Args:
            score (float): Input score.

        Returns:
            float: One minus the tail probability of the score.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None:
            out_rs = float(self._rust_engine.transform_partial(score))
            if not _kernels.is_verify_mode():
                return out_rs
        else:
            out_rs = None

        excess = score - self._baseline() - self._py_t
        if math.isnan(excess) or excess <= 0:
            out_py = 0.0
        elif not self._py_num_peaks:
            out_py = 1.0
        else:
            if self._py_gamma == 0:
                tail = math.exp(-excess / self._py_sigma)
            else:
                base = 1 + self._py_gamma * excess / self._py_sigma
                tail = base ** (-1 / self._py_gamma) if base > 0 else 0.0
            out_py = 1 - self._py_num_peaks / self._py_num_scores * tail

        if out_rs is not None:
            assert abs(out_rs - out_py) <= 1e-10 or (math.isnan(out_rs) and math.isnan(out_py))
            return out_rs
        return out_py

    def fit_transform_partial(self, score: float) -> float:
        """Transforms the score with the state before the score, then fits the score.

        Args:
            score (float): Input score.

        Returns:
            float: One minus the tail probability of the score.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_transform_partial(score))
        calibrated = self.transform_partial(score)
        self.fit_partial(score)
        return calibrated

    def fit(self, scores: NDArray[Any]) -> SPOTProbabilityCalibrator:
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
        return cast(SPOTProbabilityCalibrator, super().fit(scores))

    def transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Transforms a 1-D batch of scores against the current frozen Pareto tail."""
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
        out = np.zeros(n, dtype=np.float64)
        if n == 0 or math.isinf(self._py_t):
            return out
        excess = arr - self._baseline() - self._py_t
        pos = excess > 0
        if not pos.any():
            return out
        if not self._py_num_peaks:
            out[pos] = 1.0
            return out
        exc_pos = excess[pos]
        if self._py_gamma == 0:
            tails = np.exp(-exc_pos / self._py_sigma)
        else:
            base = 1.0 + self._py_gamma * exc_pos / self._py_sigma
            tails = np.where(
                base > 0, np.power(np.maximum(base, 1e-300), -1.0 / self._py_gamma), 0.0
            )
        out[pos] = 1.0 - (self._py_num_peaks / self._py_num_scores) * tails
        return out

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

    def _baseline(self) -> float:
        return sum(self.window_) / len(self.window_) if self.window_ else 0.0

    def _initialize(self) -> None:
        scores = np.array(self.init_scores_)
        self.init_scores_ = []
        self._py_t = float(np.quantile(scores, self.level))
        peaks = scores[scores > self._py_t] - self._py_t
        self._py_peaks.extend(peaks.tolist())
        self._py_num_peaks = len(peaks)
        self._py_num_scores = len(scores)
        self._fit()

    def _fit(self) -> None:
        if not self._py_peaks:
            return

        self._py_gamma, self._py_sigma = _grimshaw(np.array(self._py_peaks))
        ratio = self.q * self._py_num_scores / self._py_num_peaks
        if self._py_gamma == 0:
            self._py_z_q = self._py_t - self._py_sigma * math.log(ratio)
        else:
            self._py_z_q = self._py_t + self._py_sigma / self._py_gamma * (
                ratio ** (-self._py_gamma) - 1
            )


def _grimshaw(peaks: NDArray[np.float64]) -> tuple[float, float]:
    """Fits a GPD to positive peaks by maximum likelihood with Grimshaw's procedure.

    Returns:
        tuple[float, float]: The shape and the scale of the GPD.
    """
    mean, low, high = peaks.mean(), peaks.min(), peaks.max()

    def w(x: NDArray[np.float64] | float) -> NDArray[np.float64]:
        xy = np.multiply.outer(x, peaks)  # (num_x, num_peaks)
        res: NDArray[np.float64] = (1 / (1 + xy)).mean(axis=-1) * (
            1 + np.log1p(xy).mean(axis=-1)
        ) - 1
        return res

    # The roots of w other than 0 are in (-1 / high, 0) and (0, 2 (mean - low) / low^2].
    # The grids are dense near both ends of each interval.
    s = np.r_[np.geomspace(1e-6, 0.5, 20), 1 - np.geomspace(0.5, 1e-6, 20)[1:]]  # (39,) in (0, 1)
    grids = [-s / high]
    # Peaks that are almost zero make the bound overflow, so it is capped where x * peaks stays finite.
    with np.errstate(divide="ignore", over="ignore"):
        upper = min(2 * (mean - low) / low**2, 1e12 / high)
    if upper > 1e-6 / high:
        grids.append(np.geomspace(1e-6 / high, upper, 40))

    candidates = [(0.0, float(mean))]  # gamma = 0 is the exponential distribution.
    for grid in grids:
        values = w(grid)
        finite = np.isfinite(values)
        for i in np.flatnonzero(
            finite[:-1] & finite[1:] & (np.sign(values[:-1]) != np.sign(values[1:]))
        ):
            x = brentq(w, grid[i], grid[i + 1])
            gamma = float(np.log1p(x * peaks).mean())
            candidates.append((gamma, gamma / x))

    return max(candidates, key=lambda c: _log_likelihood(peaks, *c))


def _log_likelihood(peaks: NDArray[np.float64], gamma: float, sigma: float) -> float:
    if gamma == 0:
        return float(-len(peaks) * math.log(sigma) - peaks.sum() / sigma)
    return float(
        -len(peaks) * math.log(sigma) - (1 + 1 / gamma) * np.log1p(gamma / sigma * peaks).sum()
    )
