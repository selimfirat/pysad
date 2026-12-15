from __future__ import annotations

import math
from bisect import bisect_left, insort
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.utils.window import Window


def _push_sorted_window(
    window: Window,
    sorted_vals: list[float],
    score: float,
) -> None:
    """Append ``score`` to ``window`` and update ``sorted_vals`` for finite values."""
    buf = window._buffer
    if len(buf) == window.window_size:
        oldest = buf.oldest()
        if oldest is not None and not math.isnan(oldest):
            del sorted_vals[bisect_left(sorted_vals, oldest)]
    buf.append(score)
    if not math.isnan(score):
        insort(sorted_vals, score)


def _transform_conformal_partial(
    score: float,
    n: int,
    sorted_vals: list[float],
) -> float:
    """Calibrate one score against ``sorted_vals``, mapping an empty window or NaN to 0.0."""
    s = BasePostprocessor._validate_score(score)
    if n == 0 or math.isnan(s):
        return 0.0
    return bisect_left(sorted_vals, s) / n


def _transform_conformal_batch(
    calibrator: BasePostprocessor,
    scores: NDArray[Any],
    n: int,
    sorted_vals: list[float],
) -> NDArray[Any]:
    """Calibrate a score batch against ``sorted_vals``, mapping NaN to 0.0."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        return BasePostprocessor.transform(calibrator, scores)
    if len(arr) == 0 or n == 0 or not sorted_vals:
        return np.zeros(len(arr), dtype=np.float64)
    sorted_arr = np.asarray(sorted_vals, dtype=np.float64)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        safe = np.where(nan_mask, 0.0, arr)
        out = np.searchsorted(sorted_arr, safe, side="left") / n
        out[nan_mask] = 0.0
        return out
    return np.searchsorted(sorted_arr, arr, side="left") / n


def _conformal_fit_transform_1d(
    vals: list[float],
    window: Window,
    sorted_vals: list[float],
) -> NDArray[np.float64]:
    """Fits and calibrates a 1-D score batch against a sorted window in O(N log W).

    Each score is inserted into the sorted window, evicting the oldest window score first when
    the window is full, and the output is the rank of the score within the window divided by the
    current window length. ``window`` and ``sorted_vals`` are mutated in place.

    Args:
        vals: The scores to calibrate, in stream order.
        window: The bounded window holding the current window scores.
        sorted_vals: The window scores kept sorted, mutated by this call.

    Returns:
        np.float64 array of shape (len(vals),): The calibrated scores.
    """
    m = len(vals)
    out = np.empty(m, dtype=np.float64)
    if m == 0:
        return out
    _bisect_left = bisect_left
    for i, s in enumerate(vals):
        _push_sorted_window(window, sorted_vals, s)
        out[i] = _bisect_left(sorted_vals, s) / len(window)
    return out


class ConformalProbabilityCalibrator(BasePostprocessor):
    """Converts each score into the fraction of scores in the window that are lower than it, by conformal prediction :cite:`laxhammar2013online,ishimtsev2017conformal`.

    The calibrator works on the scores that the model gave when each instance arrived. This follows the sliding calibration queue of Ishimtsev et al. (2017) (LDCD), where the window holds the scores that the model gave when each instance arrived, with the test score included. When ``window_size`` is the queue length plus one, the calibrator returns one minus that conformal p-value. In contrast, Conformal Anomaly Detection (CAD) :cite:`laxhammar2013online` recomputes the nonconformity scores of all previous instances against the current training set for each new instance.

    This calibrator transforms a score into the fraction of scores in the window that are lower than it, i.e. one minus its conformal p-value. As for model scores, higher values mean more anomalous, e.g. alert when the calibrated score is above 0.95, which is a conformal p-value below 0.05.

    The target score is assumed to be fitted before it is transformed (e.g. via ``fit_transform_partial``), so it is counted in the window. For a score that is not in the window, the exact conformal p-value would be (count + 1) / (n + 1), where count is the number of scores in the window that are greater than or equal to it.

    Args:
        window_size (int): The number of scores kept in the window. Must be at least 1 (Default=300).

    Raises:
        ValueError: If window_size is less than 1.
        TypeError: If ``score`` is not convertible to float.

    Examples:
        >>> from pysad.transform.probability_calibration import ConformalProbabilityCalibrator
        >>> cal = ConformalProbabilityCalibrator()
        >>> [round(float(cal.fit_transform_partial(x)), 4) for x in [0.1, 0.2, 0.3, 0.9]]
        [0.0, 0.5, 0.6667, 0.75]
    """

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "probability"

    def __init__(self, window_size: int = 300) -> None:
        self.window_size = window_size
        self.window = Window(window_size=self.window_size)
        self._sorted_py: list[float] = []
        self._rust_engine = (
            _kernels.ConformalEngine(window_size=self.window_size)
            if _kernels.should_use_rust(None, _kernels.ConformalEngine)
            else None
        )

    @property
    def _sorted(self) -> list[float]:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return list(self._rust_engine.sorted_values())
        return self._sorted_py

    @_sorted.setter
    def _sorted(self, value: list[float]) -> None:
        self._sorted_py = value

    def fit_partial(self, score: float) -> ConformalProbabilityCalibrator:
        """Fits particular (next) timestep's score to train the postprocessor.

        Args:
            score (float): Input score.

        Returns:
            object: self.
        """
        s = self._validate_score(score)
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(s)
            if not _kernels.is_verify_mode():
                return self
        _push_sorted_window(self.window, self._sorted_py, s)
        return self

    def transform_partial(self, score: float) -> float:
        """Transforms given score.

        Args:
            score (float): Input score.

        Returns:
            float: One minus the conformal p-value of the score, or 0.0 before the first fit.
        """
        s = self._validate_score(score)
        if self._rust_engine is not None:
            p_rs = float(self._rust_engine.transform_partial(s))
            if not _kernels.is_verify_mode():
                return p_rs
            p_py = _transform_conformal_partial(s, len(self.window), self._sorted)
            assert abs(p_rs - p_py) <= 1e-10, f"Conformal verify mismatch: {p_rs} vs {p_py}"
            return p_rs
        return _transform_conformal_partial(s, len(self.window), self._sorted)

    def fit_transform_partial(self, score: float) -> float:
        s = self._validate_score(score)
        if self._rust_engine is not None:
            p_rs = float(self._rust_engine.fit_transform_partial(s))
            if not _kernels.is_verify_mode():
                return p_rs
            _push_sorted_window(self.window, self._sorted, s)
            p_py = _transform_conformal_partial(s, len(self.window), self._sorted)
            assert abs(p_rs - p_py) <= 1e-10, f"Conformal verify mismatch: {p_rs} vs {p_py}"
            return p_rs
        return super().fit_transform_partial(s)

    def fit(self, scores: NDArray[Any]) -> ConformalProbabilityCalibrator:
        """Fits all scores in stream order, keeping the last ``window_size`` scores."""
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
        ):
            self._rust_engine.fit_batch(np.asarray(scores, dtype=np.float64))
            return self
        if isinstance(scores, np.ndarray) and scores.ndim == 1:
            if len(scores) == 0:
                return self
            if len(scores) >= self.window_size and (
                self._rust_engine is None or not _kernels.is_verify_mode()
            ):
                tail = cast(
                    list[float], scores[-self.window_size :].astype(np.float64, copy=False).tolist()
                )
                self.window._buffer.clear()
                self.window._buffer.extend(tail)
                self._sorted = sorted(x for x in tail if not math.isnan(x))
                return self
            vals = cast(list[float], scores.astype(np.float64, copy=False).tolist())
            for s in vals:
                self.fit_partial(s)
            return self
        super().fit(scores)
        return self

    def transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Transforms a batch of scores against the frozen calibration window."""
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
        ):
            return np.asarray(
                self._rust_engine.transform_batch(np.asarray(scores, dtype=np.float64)),
                dtype=np.float64,
            )
        return _transform_conformal_batch(self, scores, len(self.window), self._sorted)

    def fit_transform(self, scores: NDArray[Any]) -> NDArray[Any]:
        """Fits and calibrates a 1-D score batch in ``O(N log W)`` time."""
        scores = maybe_arrow_to_numpy(scores)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
        ):
            return np.asarray(
                self._rust_engine.fit_transform_batch(np.asarray(scores, dtype=np.float64)),
                dtype=np.float64,
            )
        if (
            (self._rust_engine is None or not _kernels.is_verify_mode())
            and isinstance(scores, np.ndarray)
            and scores.ndim == 1
            and not np.isnan(scores).any()
        ):
            vals = cast(list[float], scores.astype(np.float64, copy=False).tolist())
            return _conformal_fit_transform_1d(vals, self.window, self._sorted)
        return super().fit_transform(scores)
