from __future__ import annotations

from pysad import _kernels
from pysad.core.base_statistic import BaseStatistic


class PageHinkleyMeter(BaseStatistic):
    """The Page-Hinkley statistic for sequential change-point detection.

    Tracks the cumulative deviation of the stream from its running mean in
    O(1) time and memory per observation, following Page :cite:`page1954continuous`.
    Two one-sided sums are kept, one for upward shifts and one for downward shifts::

        g+_t = max(0, g+_{t-1} + x_t - mean_t - delta)
        g-_t = min(0, g-_{t-1} + x_t - mean_t + delta)

    where ``mean_t`` is the running mean including the new observation and
    ``delta`` is the smallest shift magnitude worth accumulating. By Lindley's
    identity, clamping at zero is algebraically equivalent to Page's formulation
    of subtracting the running minimum (or maximum) of the unreflected cumulative
    sum, without storing the running extrema separately. ``get`` returns
    ``max(g+, -g-)``, the two-sided statistic. If this value exceeds
    ``threshold``, the meter sets ``drift_detected`` to True. Equality does
    not trigger an alarm. The next update resets both sums before it adds
    the new value. Small fluctuations below ``delta`` decay back toward zero
    instead of accumulating.

    The meter starts testing after ``min_instances`` observations. This avoids
    false alarms from the noisy initial mean estimate.

    ``remove`` is not supported: the running mean and the cumulative sums depend
    on the full history, so a past observation cannot be taken back.

    Args:
        delta (float): The smallest shift magnitude to accumulate, which must be
            non-negative (Default=0.0, every deviation accumulates).
        threshold (float): The positive alarm limit for the two-sided statistic
            (Default=50.0).
        min_instances (int): The minimum number of observations before testing
            for drift (Default=30).

    Raises:
        ValueError: If ``delta`` is negative, ``threshold`` is not positive, or
            ``min_instances`` is less than 1.

    Attributes:
        delta (float): The smallest shift magnitude that is accumulated.
        threshold (float): The positive alarm limit for the two-sided statistic.
        min_instances (int): The minimum number of observations before testing.
        num_items (int): The number of items that are used to update the statistic.
        mean (float): The running mean of the observations seen so far.
        g_plus (float): The upward cumulative sum (always non-negative).
        g_minus (float): The downward cumulative sum (always non-positive).
        drift_detected (bool): Whether the last update detected a drift.

    Examples:
        >>> from pysad.statistics import PageHinkleyMeter
        >>> meter = PageHinkleyMeter()
        >>> for value in [1.0, 1.0, 1.0, 10.0]:
        ...     _ = meter.update(value)
        >>> meter.get()
        6.75
        >>> meter.drift_detected
        False
    """

    __slots__ = (
        "delta",
        "threshold",
        "min_instances",
        "_py_num_items",
        "_py_mean",
        "_py_g_plus",
        "_py_g_minus",
        "_py_drift_detected",
        "_rust_engine",
    )

    def __init__(
        self,
        delta: float = 0.0,
        threshold: float = 50.0,
        min_instances: int = 30,
    ) -> None:
        if delta < 0.0:
            raise ValueError("delta must be non-negative.")
        if threshold <= 0.0:
            raise ValueError("threshold must be positive.")
        if min_instances < 1:
            raise ValueError("min_instances must be a positive integer.")

        self.delta = delta
        self.threshold = threshold
        self.min_instances = min_instances
        self._py_num_items = 0
        self._py_mean = 0.0
        self._py_g_plus = 0.0
        self._py_g_minus = 0.0
        self._py_drift_detected = False
        self._rust_engine = (
            _kernels.PageHinkleyEngine(
                delta=float(delta),
                threshold=float(threshold),
                min_instances=int(min_instances),
            )
            if _kernels.should_use_rust(None, _kernels.PageHinkleyEngine)
            else None
        )

    @property
    def num_items(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_items)
        return self._py_num_items

    @num_items.setter
    def num_items(self, value: int) -> None:
        self._py_num_items = value

    @property
    def mean(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.mean)
        return self._py_mean

    @mean.setter
    def mean(self, value: float) -> None:
        self._py_mean = value

    @property
    def g_plus(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.g_plus)
        return self._py_g_plus

    @g_plus.setter
    def g_plus(self, value: float) -> None:
        self._py_g_plus = value

    @property
    def g_minus(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.g_minus)
        return self._py_g_minus

    @g_minus.setter
    def g_minus(self, value: float) -> None:
        self._py_g_minus = value

    @property
    def drift_detected(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.drift_detected)
        return self._py_drift_detected

    @drift_detected.setter
    def drift_detected(self, value: bool) -> None:
        self._py_drift_detected = value

    def update(self, num: float) -> PageHinkleyMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, for which the statistic is used.

        Returns:
            PageHinkleyMeter: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.update(float(num))
            if not _kernels.is_verify_mode():
                return self

        if self._py_drift_detected:
            self._py_g_plus = self._py_g_minus = 0.0
            self._py_num_items = 0
            self._py_mean = 0.0

        self._py_num_items += 1
        self._py_mean += (num - self._py_mean) / self._py_num_items

        deviation = num - self._py_mean
        self._py_g_plus = max(0.0, self._py_g_plus + deviation - self.delta)
        self._py_g_minus = min(0.0, self._py_g_minus + deviation + self.delta)

        if self._py_num_items >= self.min_instances:
            self._py_drift_detected = max(self._py_g_plus, -self._py_g_minus) > self.threshold
        else:
            self._py_drift_detected = False

        if self._rust_engine is not None:
            assert abs(self._rust_engine.get() - max(self._py_g_plus, -self._py_g_minus)) <= 1e-10
            assert self._rust_engine.drift_detected == self._py_drift_detected
        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The two-sided Page-Hinkley statistic, ``max(g+, -g-)``.
        """
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.get())
        return max(self._py_g_plus, -self._py_g_minus)
