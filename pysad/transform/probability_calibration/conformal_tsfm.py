from __future__ import annotations

import math
from bisect import bisect_left
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.transform.probability_calibration.conformal_prediction import (
    _push_sorted_window,
    _transform_conformal_batch,
    _transform_conformal_partial,
)
from pysad.utils.window import Window


class ConformalTSFMCalibrator(BasePostprocessor):
    """Online conformal calibrator with adaptive target miscoverage (ACI) :cite:`gibbs2021adaptive`.

    This calibrator implements Adaptive Conformal Inference (ACI) for streaming anomaly scores.
    It keeps a sliding window of recent scores and adapts the target miscoverage level
    ``alpha_t`` based on the miscoverage events it observes. The calibrated score of an input is
    the fraction of window scores below it, i.e. one minus its conformal p-value. Higher values
    mean more anomalous.

    The ACI update rule is:

    .. math::

        \\alpha_{t+1} = \\alpha_t + \\gamma (\\alpha - \\text{err}_t)

    where ``err_t = 1`` if ``score_t > qhat_t`` else ``0``, and ``qhat_t`` is the
    ``(1 - alpha_t)``-quantile of the recent scores. The result is clipped to ``[0, 1]`` when
    ``clip_alpha`` is enabled. A momentum variant replaces ``err_t`` with a weighted average of
    past errors. The momentum variant, fixed sliding score window, and conformal rank output are
    PySAD extensions beyond :cite:`gibbs2021adaptive`.

    As for model scores, higher calibrated values mean more anomalous. Alert when the calibrated
    score exceeds ``1 - alpha`` (approximately), or equivalently when the raw score exceeds
    :attr:`threshold_`.

    Args:
        alpha (float): Target miscoverage level in (0, 1). For example, ``alpha=0.1`` targets
            90% coverage. Lower values give wider intervals / higher thresholds.
        gamma (float): Step size for alpha adaptation. Larger values adapt faster to
            distribution shifts but increase volatility.
        window_size (int): Size of the sliding window for score quantiles. Must be at least 1
            (Default=500).
        method (str): Update method, either ``"simple"`` or ``"momentum"`` (Default="simple").
        momentum_bw (float): Bandwidth for momentum update, in (0, 1). Closer to 1 gives
            smoother, longer memory (Default=0.95).
        clip_alpha (bool): Whether to clip ``alpha_t`` to ``[0, 1]`` (Default=True).

    Raises:
        ValueError: If ``alpha`` not in (0, 1), ``gamma <= 0``, ``window_size < 1``,
            ``method`` not in {"simple", "momentum"}, or ``momentum_bw`` not in (0, 1).
        TypeError: If ``score`` is not convertible to float.

    Attributes:
        alpha_t (float): Current adaptive miscoverage level ``alpha_t``.
        threshold_ (float): Current adaptive threshold ``qhat_t``, the
            ``(1 - alpha_t)``-quantile of the window.

    Examples:
        >>> from pysad.transform.probability_calibration import ConformalTSFMCalibrator
        >>> cal = ConformalTSFMCalibrator(alpha=0.1, gamma=0.05)
        >>> [round(float(cal.fit_transform_partial(x)), 4) for x in [0.1, 0.2, 0.3, 0.9]]
        [0.0, 1.0, 1.0, 1.0]
    """

    __bibtex__ = """
@inproceedings{gibbs2021adaptive,
  title={Adaptive conformal inference under distribution shift},
  author={Gibbs, Isaac and Candès, Emmanuel},
  booktitle={Advances in Neural Information Processing Systems},
  volume={34},
  pages={1660--1672},
  year={2021}
}
"""

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "probability"

    def __init__(
        self,
        alpha: float,
        gamma: float,
        window_size: int = 500,
        method: str = "simple",
        momentum_bw: float = 0.95,
        clip_alpha: bool = True,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1).")
        if gamma <= 0:
            raise ValueError("gamma must be positive.")
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if method not in ("simple", "momentum"):
            raise ValueError(f"method must be 'simple' or 'momentum', got '{method}'.")
        if not 0 < momentum_bw < 1:
            raise ValueError("momentum_bw must be in (0, 1).")

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window_size = int(window_size)
        self.method = method
        self.momentum_bw = float(momentum_bw)
        self.clip_alpha = bool(clip_alpha)

        self.window = Window(window_size=self.window_size)
        self._sorted: list[float] = []
        self._alphat = float(alpha)
        self._weighted_err_sum: float = 0.0
        self._weight_sum: float = 0.0
        self._rust_engine = (
            _kernels.ConformalTsfmCalibratorEngine(
                alpha=self.alpha,
                gamma=self.gamma,
                window_size=self.window_size,
                method=self.method,
                momentum_bw=self.momentum_bw,
                clip_alpha=self.clip_alpha,
            )
            if _kernels.should_use_rust(None, _kernels.ConformalTsfmCalibratorEngine)
            else None
        )

    @property
    def alpha_t(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.alpha_t)
        return self._alphat

    @property
    def threshold_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.threshold)
        return self._compute_qhat()

    def _compute_qhat(self) -> float:
        """Compute the ``(1 - alpha_t)``-quantile of the non-missing scores in the window."""
        n = len(self._sorted)
        if n == 0:
            return 0.0
        q_level = float(np.clip(1.0 - self._alphat, 0.0, 1.0))
        idx = int(math.ceil(q_level * n)) - 1
        idx = max(0, min(idx, n - 1))
        return float(self._sorted[idx])

    def _miscoverage(self, score: float, qhat: float) -> float:
        """Return the ACI miscoverage event: 1 if ``score`` exceeds ``qhat``, else 0."""
        if self._alphat >= 1.0:
            return 1.0
        if self._alphat <= 0.0:
            return 0.0
        return float(score > qhat)

    def _update_alpha(self, err_t: float) -> float:
        """Update ``alpha_t`` using the ACI update rule and return the new value."""
        if self.method == "simple":
            self._alphat = self._alphat + self.gamma * (self.alpha - err_t)
        else:
            self._weighted_err_sum = self.momentum_bw * self._weighted_err_sum + err_t
            self._weight_sum = self.momentum_bw * self._weight_sum + 1.0
            weighted_err = self._weighted_err_sum / self._weight_sum
            self._alphat = self._alphat + self.gamma * (self.alpha - weighted_err)
        if self.clip_alpha:
            self._alphat = float(np.clip(self._alphat, 0.0, 1.0))
        return self._alphat

    def fit_partial(self, score: float) -> ConformalTSFMCalibrator:
        """Fit the next score: compute the miscoverage event, update ``alpha_t``, add the score.

        The quantile is computed from the window before the score is added, matching the online
        workflow where a score is evaluated against past data before the model learns from it.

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
        qhat = self._compute_qhat()
        err_t = self._miscoverage(score, qhat)
        self._update_alpha(err_t)
        _push_sorted_window(self.window, self._sorted, score)

        return self

    def transform_partial(self, score: float) -> float:
        """Transform the score using the current window, without changing the state.

        Returns the fraction of window scores below the input score, or 0.0 if the window is
        empty or the score is missing.

        Args:
            score (float): Input score.

        Returns:
            float: Fraction of window scores below the input score, or ``0.0`` if the window is empty.
        """
        score = self._validate_score(score)
        if self._rust_engine is not None:
            out_rs = float(self._rust_engine.transform_partial(score))
            if not _kernels.is_verify_mode():
                return out_rs
            out_py = _transform_conformal_partial(score, len(self.window), self._sorted)
            assert abs(out_rs - out_py) <= 1e-10
            return out_rs
        return _transform_conformal_partial(score, len(self.window), self._sorted)

    def fit_transform_partial(self, score: float) -> float:
        """Transform the score with the state before the score, then fit the score.

        This matches the standard online workflow: predict/transform using past data, then learn
        from the new observation.

        Args:
            score (float): Input score.

        Returns:
            float: Calibrated score (empirical p-value).
        """
        score = self._validate_score(score)
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_transform_partial(score))
        calibrated = self.transform_partial(score)
        self.fit_partial(score)
        return calibrated

    def fit(self, scores: NDArray[Any]) -> ConformalTSFMCalibrator:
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
        return cast(ConformalTSFMCalibrator, super().fit(scores))

    def transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Transforms a batch of scores against the frozen calibration window and alpha_t."""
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
        return _transform_conformal_batch(self, scores, len(self.window), self._sorted)

    def _fit_transform_1d(self, scores: NDArray[Any]) -> NDArray[np.float64]:
        m = len(scores)
        out = np.empty(m, dtype=np.float64)
        if m == 0:
            return out
        window = self.window
        sorted_vals = self._sorted
        _bisect_left = bisect_left
        _miscoverage = self._miscoverage
        _update_alpha = self._update_alpha
        vals = cast(list[float], scores.astype(np.float64, copy=False).tolist())
        for i, s in enumerate(vals):
            # Transform with the current state (before adding s).
            n_curr = len(window)
            out[i] = 0.0 if n_curr == 0 else _bisect_left(sorted_vals, s) / n_curr

            # Fit: compute qhat from the current window, update alpha, then add s.
            qhat = self._compute_qhat()
            err_t = _miscoverage(s, qhat)
            _update_alpha(err_t)
            _push_sorted_window(window, sorted_vals, s)
        return out

    def fit_transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Fits and calibrates a 1-D score batch in ``O(N log W)`` time."""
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
        if isinstance(scores, np.ndarray) and scores.ndim == 1 and not np.isnan(scores).any():
            return self._fit_transform_1d(scores)
        return super().fit_transform(scores)
