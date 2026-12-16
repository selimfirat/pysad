from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.statistics import OnlinePeriodicityMeter
from pysad.transform.preprocessing import ModifiedSTLResidualTransformer
from pysad.utils.validation import check_univariate
from pysad.utils.window import RingBuffer, _median_and_mad_sorted


@lru_cache(maxsize=1024)
def _critical_value(alpha: float, num_tails: float, n: int, i: int) -> float:
    # The critical value of the i-th ESD test on n values. It depends only on these numbers, so it
    # is computed once instead of once per scored instance.
    p = 1.0 - alpha / (num_tails * (n - i + 1))
    t_value = t.ppf(p, n - i - 1)
    return float(((n - i) * t_value) / np.sqrt((n - i - 1 + t_value**2) * (n - i + 1)))


def _median_mad_sorted(sub: NDArray[np.float64]) -> tuple[float, float]:
    """Returns ``(median, 1.4826 * MAD)`` of sorted 1-D slice ``sub`` in O(log m) time."""
    center, mad = _median_and_mad_sorted(sub)
    return center, 1.4826 * mad


@dataclass(slots=True)
class _PrefixSums:
    """Precomputed prefix sums for O(1) window mean/variance queries.

    Attributes:
        ref: Reference value (median of sorted residuals).
        left_s1: Cumulative sums to the left of ``ref`` (inclusive at mid).
        right_s1: Cumulative sums to the right of ``ref`` (inclusive at mid).
        left_s2: Cumulative sums of squares to the left of ``ref``.
        right_s2: Cumulative sums of squares to the right of ``ref``.
        mid: Index of ``ref`` in the sorted array.
    """

    ref: float
    left_s1: NDArray[np.float64]
    right_s1: NDArray[np.float64]
    left_s2: NDArray[np.float64]
    right_s2: NDArray[np.float64]
    mid: int


@dataclass(slots=True)
class _ESDState:
    """Mutable state for a single ESD test run on a sorted window.

    Attributes:
        s: Sorted residuals.
        orig_idx: Original indices of sorted residuals.
        lo: Current lower bound of unpeeled region.
        hi: Current upper bound of unpeeled region.
        target_idx: Original index of the instance being scored.
        target_stat: Test statistic of the target if it was peeled, else None.
    """

    s: NDArray[np.float64]
    orig_idx: NDArray[np.intp]
    lo: int
    hi: int
    target_idx: int
    target_stat: float | None = None


class SeasonalESD(BaseModel):
    """Flags seasonal anomalies in a univariate stream with the Seasonal ESD (S-ESD) test over a sliding window :cite:`hochenbaum2017automatic`.

    This is the S-ESD method of the paper (Eq. 5). It computes the modified STL residual ``X - seasonal - median(X)`` over a fixed-size window, with the periodic STL of R (see :class:`pysad.transform.preprocessing.ModifiedSTLResidualTransformer`), then applies generalized ESD with the mean and the standard deviation to the residuals. The reference implementation of the paper, Twitter's AnomalyDetection R package, has no S-ESD: it always uses the median and the MAD, as :class:`SeasonalHybridESD` does. This model follows the R package in everything else. The test stops when the scale of the remaining values is at most ``window_size`` times the float64 machine epsilon times the largest absolute value in the window, a bound on the rounding error of the residuals, where R stops only when the MAD is exactly 0, so that the floating-point noise of a series without anomalies raises no alerts. The paper runs the test on a full batch. This model runs it on the most recent ``window_size`` values for each instance.

    The score of an instance is the ESD test statistic of the newest value if the test flags it as an anomaly, else 0.0. The score is 0.0 until the window holds ``window_size`` values.

    When ``auto_period=True``, the model estimates the period online using :class:`pysad.statistics.OnlinePeriodicityMeter` and updates the seasonal decomposition when the estimated period changes. The period meter uses a sliding window of ``period_window_size`` observations (defaulting to ``window_size``). The initial ``period`` is used until the meter produces its first valid estimate.

    Args:
        period (int | None): Number of observations in one seasonal period. It must be at least 2.
            Optional when ``auto_period=True``; required otherwise.
        window_size (int): Number of recent observations used for STL and ESD.
            When ``auto_period=False``, it must be greater than ``2 * period``.
            When ``auto_period=True``, it must be greater than ``2 * min_period``.
        max_anomalies (float): Maximum number of anomalies that ESD tests in each window,
            as a fraction of ``window_size``, greater than 0 and at most 0.49.
            The test looks for ``max(1, int(max_anomalies * window_size))`` anomalies (Default=0.1).
        alpha (float): ESD significance level, strictly between 0 and 1 (Default=0.05).
        direction (str): Which anomalies the test flags: ``"pos"`` for high values,
            ``"neg"`` for low values, or ``"both"`` for both, with the critical values of a
            two-sided test (Default="pos").
        robust (bool): Whether to use robust STL fitting (Default=True).
        auto_period (bool): Whether to estimate the period online with
            :class:`pysad.statistics.OnlinePeriodicityMeter` (Default=False).
        period_window_size (int | None): Window size for the period meter.
            Defaults to ``window_size``. Must be at least 4.
        min_period (int): Minimum period to accept from the meter (Default=2).
        max_period (int | None): Maximum period to accept from the meter.
            Defaults to ``period_window_size // 2`` (the Nyquist limit).

    Raises:
        ValueError: If validation fails for the provided parameters.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import SeasonalESD
        >>> model = SeasonalESD(period=6, window_size=25)
        >>> _ = model.fit_score(np.sin(2 * np.pi * np.arange(30) / 6).reshape(-1, 1))
        >>> model.score_partial(np.array([10.0])) > 0.0
        True
    """

    _use_median = False
    _has_decision_rule: ClassVar[bool] = True

    def _decide_from_score(self, score: float) -> int:
        return 1 if score > 0.0 else 0

    @staticmethod
    def _resolve_period_params(
        period: int | None,
        window_size: int,
        auto_period: bool,
        period_window_size: int | None,
        min_period: int,
        max_period: int | None,
    ) -> tuple[int, int, int]:
        if min_period < 2:
            raise ValueError("min_period must be at least 2.")
        if period_window_size is not None and period_window_size < 4:
            raise ValueError("period_window_size must be at least 4.")

        resolved_pws = period_window_size if period_window_size is not None else window_size
        resolved_max = max_period if max_period is not None else resolved_pws // 2

        if auto_period:
            return SeasonalESD._resolve_auto_period(
                period, window_size, min_period, resolved_max, resolved_pws
            )

        return SeasonalESD._resolve_fixed_period(period, window_size, resolved_pws, resolved_max)

    @staticmethod
    def _resolve_auto_period(
        period: int | None,
        window_size: int,
        min_period: int,
        resolved_max: int,
        resolved_pws: int,
    ) -> tuple[int, int, int]:
        resolved_period = min_period if period is None else period
        if window_size <= 2 * min_period:
            raise ValueError(
                "window_size must be greater than 2 * min_period when auto_period=True."
            )
        if resolved_max < min_period:
            raise ValueError("max_period must be at least min_period.")
        return resolved_period, resolved_pws, resolved_max

    @staticmethod
    def _resolve_fixed_period(
        period: int | None,
        window_size: int,
        resolved_pws: int,
        resolved_max: int,
    ) -> tuple[int, int, int]:
        if period is None:
            raise ValueError("period is required when auto_period=False.")
        if period < 2:
            raise ValueError("period must be at least 2.")
        if window_size <= 2 * period:
            raise ValueError("window_size must be greater than 2 * period.")
        return period, resolved_pws, resolved_max

    def __init__(
        self,
        period: int | None = None,
        window_size: int = 100,
        max_anomalies: float = 0.1,
        alpha: float = 0.05,
        direction: str = "pos",
        robust: bool = True,
        auto_period: bool = False,
        period_window_size: int | None = None,
        min_period: int = 2,
        max_period: int | None = None,
    ) -> None:
        if not 0 < max_anomalies <= 0.49:
            raise ValueError("max_anomalies must be greater than 0 and at most 0.49.")
        if not np.isfinite(alpha) or not (0 < alpha < 1):
            raise ValueError("alpha must be finite and between 0 and 1.")
        if direction not in ("pos", "neg", "both"):
            raise ValueError("direction must be 'pos', 'neg' or 'both'.")

        resolved_period, resolved_pws, resolved_max = self._resolve_period_params(
            period, window_size, auto_period, period_window_size, min_period, max_period
        )

        self.auto_period = auto_period
        self.period_window_size = resolved_pws
        self.min_period = min_period
        self.max_period = resolved_max
        self.period = resolved_period
        self.window_size = window_size
        self.max_anomalies = max_anomalies
        self.alpha = alpha
        self.direction = direction
        self.robust = bool(robust)
        self._window = RingBuffer(window_size)
        self.residual_transformer = ModifiedSTLResidualTransformer(
            period=resolved_period, window_size=window_size, robust=robust
        )
        self._period_meter: OnlinePeriodicityMeter | None = (
            OnlinePeriodicityMeter(window_size=resolved_pws) if auto_period else None
        )
        self._rust_engine = (
            _kernels.SeasonalEsdEngine(
                period=int(resolved_period),
                window_size=int(window_size),
                max_anomalies=float(max_anomalies),
                alpha=float(alpha),
                direction=direction,
                robust=self.robust,
                use_median=bool(self._use_median),
            )
            if _kernels.should_use_rust(None, _kernels.SeasonalEsdEngine)
            else None
        )

    def _as_value(self, X: NDArray[np.float64]) -> float:
        return check_univariate(X, "SeasonalESD")

    def _center_scale(self, values: NDArray[np.float64]) -> tuple[float, float]:
        return float(values.mean()), float(values.std(ddof=1))

    def _critical_value(self, n: int, i: int) -> float:
        return _critical_value(self.alpha, 2.0 if self.direction == "both" else 1.0, n, i)

    @staticmethod
    def _build_prefix_sums(s: NDArray[np.float64]) -> _PrefixSums:
        """Builds prefix sums for O(1) window mean/variance queries."""
        n = s.shape[0]
        mid = n >> 1
        ref = float(s[mid])
        d = s - ref
        right_len = n - mid
        right_s1 = np.empty(right_len + 1, dtype=np.float64)
        right_s2 = np.empty(right_len + 1, dtype=np.float64)
        right_s1[0] = 0.0
        right_s2[0] = 0.0
        dr = d[mid:]
        np.cumsum(dr, out=right_s1[1:])
        np.cumsum(dr * dr, out=right_s2[1:])

        left_s1 = np.empty(mid + 1, dtype=np.float64)
        left_s2 = np.empty(mid + 1, dtype=np.float64)
        left_s1[mid] = 0.0
        left_s2[mid] = 0.0
        if mid > 0:
            dl_rev = d[mid - 1 :: -1]
            left_s1[mid - 1 :: -1] = np.cumsum(dl_rev)
            left_s2[mid - 1 :: -1] = np.cumsum(dl_rev * dl_rev)
        return _PrefixSums(ref, left_s1, right_s1, left_s2, right_s2, mid)

    def _select_extreme(
        self,
        direction: str,
        s: NDArray[np.float64],
        state: _ESDState,
        center: float,
        scale: float,
    ) -> tuple[bool, float]:
        if direction == "pos":
            return False, (float(s[state.hi]) - center) / scale
        if direction == "neg":
            return True, (center - float(s[state.lo])) / scale
        return self._select_extreme_both(s, state, center, scale)

    def _select_extreme_both(
        self,
        s: NDArray[np.float64],
        state: _ESDState,
        center: float,
        scale: float,
    ) -> tuple[bool, float]:
        stat_lo = abs(float(s[state.lo]) - center) / scale
        stat_hi = abs(float(s[state.hi]) - center) / scale
        if stat_lo != stat_hi:
            return (True, stat_lo) if stat_lo > stat_hi else (False, stat_hi)
        min_lo = int(state.orig_idx[state.lo])
        if s[state.hi - 1] == s[state.hi]:
            p_tie = state.lo + int(
                np.searchsorted(s[state.lo : state.hi + 1], s[state.hi], side="left")
            )
            min_hi = int(state.orig_idx[p_tie])
        else:
            min_hi = int(state.orig_idx[state.hi])
        return min_lo < min_hi, stat_lo

    def _peel_extreme(self, state: _ESDState, pick_low: bool) -> int:
        if pick_low:
            peeled_idx = int(state.orig_idx[state.lo])
            state.lo += 1
            return peeled_idx
        if state.hi > state.lo and state.s[state.hi - 1] == state.s[state.hi]:
            return self._peel_tied_high(state)
        peeled_idx = int(state.orig_idx[state.hi])
        state.hi -= 1
        return peeled_idx

    def _peel_tied_high(self, state: _ESDState) -> int:
        p = state.lo + int(
            np.searchsorted(state.s[state.lo : state.hi + 1], state.s[state.hi], side="left")
        )
        peeled_idx = int(state.orig_idx[p])
        state.orig_idx[p : state.hi] = state.orig_idx[p + 1 : state.hi + 1]
        state.hi -= 1
        return peeled_idx

    def _window_center_scale(
        self,
        s: NDArray[np.float64],
        lo: int,
        hi: int,
        prefix: _PrefixSums,
    ) -> tuple[float, float]:
        if self._use_median:
            return _median_mad_sorted(s[lo : hi + 1])
        m = hi - lo + 1
        mid = prefix.mid
        if lo <= mid <= hi + 1:
            sum1 = float(prefix.left_s1[lo] + prefix.right_s1[hi + 1 - mid])
            sum2 = float(prefix.left_s2[lo] + prefix.right_s2[hi + 1 - mid])
            mean_shifted = sum1 / m
            center = prefix.ref + mean_shifted
            var = (sum2 - sum1 * mean_shifted) / (m - 1)
            scale = float(np.sqrt(var)) if var > 0.0 else 0.0
            return center, scale
        return self._center_scale(s[lo : hi + 1])

    def _esd_target(self, values: NDArray[np.float64], min_scale: float, target_idx: int) -> float:
        arr = np.asarray(values, dtype=np.float64)
        n = arr.shape[0]
        max_k = max(1, int(self.max_anomalies * n))
        orig_idx = np.argsort(arr, kind="stable")
        s = arr[orig_idx]

        if self._use_median:
            prefix = _PrefixSums(0.0, arr, arr, arr, arr, n >> 1)
        else:
            prefix = self._build_prefix_sums(s)

        state = _ESDState(s, orig_idx, 0, n - 1, target_idx)

        for i in range(1, max_k + 1):
            result = self._run_esd_iteration(i, n, state, prefix, min_scale)
            if result is not None:
                return result

        return 0.0

    def _run_esd_iteration(
        self,
        iteration: int,
        n: int,
        state: _ESDState,
        prefix: _PrefixSums,
        min_scale: float,
    ) -> float | None:
        if state.hi - state.lo + 1 <= 1:
            return 0.0

        center, scale = self._window_center_scale(state.s, state.lo, state.hi, prefix)
        if scale <= min_scale:
            return 0.0

        pick_low, statistic = self._select_extreme(self.direction, state.s, state, center, scale)
        peeled_idx = self._peel_extreme(state, pick_low)

        critical_value = self._critical_value(n, iteration)
        if peeled_idx == state.target_idx:
            state.target_stat = float(statistic)
        if state.target_stat is not None and statistic > critical_value:
            return state.target_stat
        return None

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> SeasonalESD:
        """Adds the next instance to the model window.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value.
            y (int or None): Ignored. Present for API consistency (Default=None).

        Returns:
            object: self.
        """
        value = self._as_value(X)
        if self._rust_engine is not None:
            if self.auto_period:
                self._window.append(value)
                period_before = self.period
                self._update_period_if_needed(value)
                if self.period != period_before:
                    self._rust_engine = _kernels.SeasonalEsdEngine(
                        period=int(self.period),
                        window_size=int(self.window_size),
                        max_anomalies=float(self.max_anomalies),
                        alpha=float(self.alpha),
                        direction=self.direction,
                        robust=self.robust,
                        use_median=bool(self._use_median),
                    )
                    self._rust_engine.set_window_values(self._window.window_view().tolist())
                else:
                    self._rust_engine.fit_scalar(value)
            else:
                self._rust_engine.fit_scalar(value)
                if _kernels._verify_active:
                    self._window.append(value)
            return self

        self._window.append(value)

        if self.auto_period:
            self._update_period_if_needed(value)

        return self

    def _update_period_if_needed(self, value: float) -> None:
        if self._period_meter is None:
            return
        self._period_meter.update(value)
        estimated_period = self._period_meter.get()
        if estimated_period <= 0:
            return
        new_period = int(round(estimated_period))
        if not self._is_valid_new_period(new_period):
            return
        self.period = new_period
        self.residual_transformer = ModifiedSTLResidualTransformer(
            period=new_period,
            window_size=self.window_size,
            robust=self.residual_transformer.robust,
        )

    def _is_valid_new_period(self, new_period: int) -> bool:
        return (
            self.min_period <= new_period <= self.max_period
            and new_period != self.period
            and self.window_size > 2 * new_period
        )

    def _score_window(self, values: NDArray[np.float64]) -> float:
        residuals = self.residual_transformer.transform_window(values)
        # The rounding error of the residuals grows with the window size and the largest value.
        return self._esd_target(
            residuals,
            min_scale=float(
                self.window_size * np.finfo(np.float64).eps * float(np.abs(values).max())
            ),
            target_idx=values.shape[0] - 1,
        )

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the next instance in the window that ends with it, without adding it to the window.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value.

        Returns:
            float: The ESD test statistic of ``X`` if the test flags it as an anomaly, else 0.0.
            Higher scores represent more anomalous instances.
        """
        value = self._as_value(X)
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(value))
            if not _kernels._verify_active:
                return s_rs
            if len(self._window) + 1 < self.window_size:
                s_py = 0.0
            else:
                window = self._window.window_view()
                if len(self._window) == self.window_size:
                    window = window[1:]
                s_py = self._score_window(np.append(window, value))
            assert abs(s_rs - s_py) <= 1e-8, f"SeasonalESD score mismatch: {s_rs} vs {s_py}"
            return s_rs

        if len(self._window) + 1 < self.window_size:
            return 0.0

        # The window without the oldest item (which would be evicted when the new item arrives).
        window = self._window.window_view()
        if len(self._window) == self.window_size:
            window = window[1:]
        candidate = np.append(window, value)
        return self._score_window(candidate)

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Adds the next instance to the window and scores it.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value.
            y (int or None): Ignored. Present for API consistency (Default=None).

        Returns:
            float: The ESD test statistic of ``X`` if the test flags it as an anomaly, else 0.0.
        """
        if self._rust_engine is not None and not _kernels._verify_active and not self.auto_period:
            return float(self._rust_engine.fit_score_scalar(self._as_value(X)))

        self.fit_partial(X, y)
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_current_scalar())
            if _kernels._verify_active:
                s_py = (
                    0.0
                    if len(self._window) < self.window_size
                    else self._score_window(self._window.window_view())
                )
                assert abs(s_rs - s_py) <= 1e-8, f"SeasonalESD fit_score mismatch: {s_rs} vs {s_py}"
            return s_rs
        if len(self._window) < self.window_size:
            return 0.0
        return self._score_window(self._window.window_view())

    def fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> SeasonalESD:
        """Fits all instances in ``X`` sequentially."""
        if (
            self._rust_engine is not None
            and not self.auto_period
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Scores all instances in ``X`` without mutating the window."""
        if (
            self._rust_engine is not None
            and not self.auto_period
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)), dtype=np.float64
            )
        return super().score(X)

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        """Scores and fits all instances in ``X`` in prequential order."""
        if (
            self._rust_engine is not None
            and not self.auto_period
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


class SeasonalHybridESD(SeasonalESD):
    """Flags seasonal anomalies in a univariate stream with the Seasonal Hybrid ESD (S-H-ESD) test over a sliding window :cite:`hochenbaum2017automatic`.

    This is the S-H-ESD method of the paper. It uses the same periodic modified STL residual as :class:`SeasonalESD`, then replaces the mean and the standard deviation of ESD with the median and the MAD-based scale (1.4826 times the MAD) in the test statistic. For each window, the test flags the anomalies that ``AnomalyDetectionVec(window, max_anoms = max_anomalies, direction = direction, alpha = alpha, period = period)`` of Twitter's AnomalyDetection R package, the reference implementation of the paper, flags. The exception is an even ``window_size``, for which the robust STL sometimes differs from R, as :class:`pysad.transform.preprocessing.ModifiedSTLResidualTransformer` documents. Use an odd ``window_size`` to match R. The test stops when the scale of the remaining values is at most ``window_size`` times the float64 machine epsilon times the largest absolute value in the window, a bound on the rounding error of the residuals, where R stops only when the MAD is exactly 0, so that the floating-point noise of a series without anomalies raises no alerts. The paper runs the test on a full batch. This model runs it on the most recent ``window_size`` values for each instance.

    The score of an instance is the test statistic of the newest value if the test flags it as an anomaly, else 0.0. The score is 0.0 until the window holds ``window_size`` values.

    When ``auto_period=True``, the model estimates the period online using :class:`pysad.statistics.OnlinePeriodicityMeter` and updates the seasonal decomposition when the estimated period changes. The period meter uses a sliding window of ``period_window_size`` observations (defaulting to ``window_size``). The initial ``period`` is used until the meter produces its first valid estimate.

    Args:
        period (int | None): Number of observations in one seasonal period. It must be at least 2.
            Optional when ``auto_period=True``; required otherwise.
        window_size (int): Number of recent observations used for STL and ESD.
            When ``auto_period=False``, it must be greater than ``2 * period``.
            When ``auto_period=True``, it must be greater than ``2 * min_period``.
        max_anomalies (float): Maximum number of anomalies that ESD tests in each window,
            as a fraction of ``window_size``, greater than 0 and at most 0.49.
            The test looks for ``max(1, int(max_anomalies * window_size))`` anomalies (Default=0.1).
        alpha (float): ESD significance level, strictly between 0 and 1 (Default=0.05).
        direction (str): Which anomalies the test flags: ``"pos"`` for high values,
            ``"neg"`` for low values, or ``"both"`` for both, with the critical values of a
            two-sided test (Default="pos").
        robust (bool): Whether to use robust STL fitting (Default=True).
        auto_period (bool): Whether to estimate the period online with
            :class:`pysad.statistics.OnlinePeriodicityMeter` (Default=False).
        period_window_size (int | None): Window size for the period meter.
            Defaults to ``window_size``. Must be at least 4.
        min_period (int): Minimum period to accept from the meter (Default=2).
        max_period (int | None): Maximum period to accept from the meter.
            Defaults to ``period_window_size // 2`` (the Nyquist limit).

    Raises:
        ValueError: If validation fails for the provided parameters.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import SeasonalHybridESD
        >>> model = SeasonalHybridESD(period=6, window_size=25)
        >>> _ = model.fit_score(np.sin(2 * np.pi * np.arange(30) / 6).reshape(-1, 1))
        >>> model.score_partial(np.array([10.0])) > 0.0
        True
    """

    _use_median = True
