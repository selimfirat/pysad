from __future__ import annotations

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
        "num_items",
        "mean",
        "g_plus",
        "g_minus",
        "drift_detected",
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
        self.num_items = 0
        self.mean = 0.0
        self.g_plus = 0.0
        self.g_minus = 0.0
        self.drift_detected = False

    def update(self, num: float) -> PageHinkleyMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, for which the statistic is used.

        Returns:
            PageHinkleyMeter: self.
        """
        if self.drift_detected:
            self.g_plus = self.g_minus = 0.0
            self.num_items = 0
            self.mean = 0.0

        self.num_items += 1
        self.mean += (num - self.mean) / self.num_items

        deviation = num - self.mean
        self.g_plus = max(0.0, self.g_plus + deviation - self.delta)
        self.g_minus = min(0.0, self.g_minus + deviation + self.delta)

        if self.num_items >= self.min_instances:
            self.drift_detected = self.get() > self.threshold
        else:
            self.drift_detected = False

        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The two-sided Page-Hinkley statistic, ``max(g+, -g-)``.
        """
        return max(self.g_plus, -self.g_minus)
