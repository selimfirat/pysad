from __future__ import annotations

import math
from collections import deque

from pysad.core.base_statistic import BaseStatistic

_DELTA_RANGE_ERROR = "delta must be in (0, 1)."


def _hoeffding_bound(window_size: int, delta: float) -> float:
    """Returns the Hoeffding bound for a window of binary values.

    Args:
        window_size (int): The number of values in the window.
        delta (float): The probability bound of the test, in (0, 1).

    Returns:
        float: The bound on the difference between two window means.
    """
    return math.sqrt(-math.log(delta) / (2.0 * window_size))


class _SlidingErrorWindow:
    """Keeps a bounded window of error indicators and their sum.

    Args:
        window_size (int): The number of values in the window.

    Attributes:
        window_size (int): The number of values in the window.
        num_errors (float): The sum of the values in the window.
    """

    __slots__ = ("window_size", "values", "num_errors")

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size
        self.values: deque[float] = deque(maxlen=window_size)
        self.num_errors = 0.0

    @property
    def is_full(self) -> bool:
        """Returns whether the window contains all expected values."""
        return len(self.values) == self.window_size

    @property
    def error_rate(self) -> float:
        """Returns the error rate of the values in the window."""
        return self.num_errors / len(self.values) if self.values else 0.0

    def update(self, num: float) -> None:
        """Adds a value and removes the oldest value when the window is full.

        Args:
            num (float): The incoming error indicator.
        """
        if self.is_full:
            self.num_errors -= self.values[0]
        self.values.append(num)
        self.num_errors += num


class FHDDMMeter(BaseStatistic):
    """The FHDDM drift detector, which compares the accuracy in a sliding window with its best value.

    Follows the Fast Hoeffding Drift Detection Method of Pesaranghader and Viktor
    :cite:`pesaranghader2016fast`. Each value is 1 for an error and 0 for a correct
    prediction. The meter keeps the last ``window_size`` values. When the window is
    full, it computes the accuracy ``mu_t`` of the window and the largest accuracy
    ``mu_m`` of a full window since the last drift. It reports a drift when::

        mu_m - mu_t >= sqrt(ln(1 / delta) / (2 * window_size))

    The right side is the Hoeffding bound ``epsilon_d`` of the paper. ``get`` returns
    the error rate of the values in the window.

    The paper inserts 1 for a correct prediction. The meter reads 1 for an error, as
    :class:`DDMMeter` does, and uses ``1 - value`` as the paper's value. The paper
    has no warning level, so the meter reports only drifts. The update after a drift
    starts a new run: it empties the window and forgets ``mu_m``, as the reset of
    the paper does. Each update takes O(1) time and O(``window_size``) memory.

    The authors' Tornado implementation and the river implementation use ``>`` in the
    test. The meter uses ``>=``, as Corollary I of the paper does. The two differ only
    when ``mu_m - mu_t`` is exactly ``epsilon_d``. River also reads 1 for an error
    but keeps the largest mean of its input, so it detects a fall of the error
    rate. River therefore matches the paper and the meter only if you pass it
    ``1 - value``.

    ``remove`` is not supported, because the detector decides when it forgets values.

    Args:
        window_size (int): The number of the last values in the window, ``n`` in the
            paper (Default=100).
        delta (float): The probability bound of the Hoeffding test, in (0, 1). Smaller
            values give fewer false drifts and later detections (Default=1e-6).

    Raises:
        ValueError: If ``window_size`` is less than 1 or ``delta`` is not in (0, 1).

    Attributes:
        window_size (int): The number of the last values in the window.
        delta (float): The probability bound of the Hoeffding test.
        epsilon (float): The Hoeffding bound ``epsilon_d`` of the drift test.
        num_items (int): The number of values since the last drift.
        drift_detected (bool): Whether the last update detected a drift.
    """

    __slots__ = (
        "window_size",
        "delta",
        "epsilon",
        "num_items",
        "drift_detected",
        "_window",
        "_min_errors",
    )

    def __init__(self, window_size: int = 100, delta: float = 1e-6) -> None:
        if window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        if not 0.0 < delta < 1.0:
            raise ValueError(_DELTA_RANGE_ERROR)

        self.window_size = window_size
        self.delta = delta
        self.epsilon = _hoeffding_bound(window_size, delta)
        self.drift_detected = False
        self._reset()

    def _reset(self) -> None:
        self.num_items = 0
        self._window = _SlidingErrorWindow(self.window_size)
        self._min_errors = math.inf

    def update(self, num: float) -> FHDDMMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, 1 for an error and 0 for a correct prediction.

        Returns:
            object: self.
        """
        if self.drift_detected:
            self.drift_detected = False
            self._reset()

        self.num_items += 1
        self._window.update(num)
        if not self._window.is_full:
            return self

        self._min_errors = min(self._min_errors, self._window.num_errors)
        self.drift_detected = (
            self._window.num_errors - self._min_errors
        ) / self.window_size >= self.epsilon

        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The error rate of the values in the window.
        """
        return self._window.error_rate


class FHDDMSMeter(BaseStatistic):
    """The FHDDMS drift detector, which stacks short and long accuracy windows.

    Follows the Stacking Fast Hoeffding Drift Detection Method of Pesaranghader,
    Viktor, and Paquet :cite:`pesaranghader2018reservoir` (Section 5.3). Each value
    is 1 for an error and 0 for a correct prediction. The meter keeps a short sliding
    window and a long sliding window. It reports a drift when the accuracy of either
    window falls by at least its Hoeffding bound::

        accuracy_drop >= sqrt(ln(1 / delta) / (2 * window_size))

    The short window detects abrupt drifts faster. The long window detects gradual
    drifts with fewer false negatives. ``get`` returns the error rate of the long
    window.

    The paper inserts 1 for a correct prediction. The meter reads 1 for an error, as
    :class:`FHDDMMeter` does, and uses ``1 - value`` as the paper's value. The paper
    has no warning level, so the meter reports only drifts. The paper resets its
    windows before it returns a drift. The meter resets before the next update, as
    the other PySAD drift meters do. The update empties both windows and forgets
    their best accuracies. Each update takes O(1) time and
    O(``short_window_size + long_window_size``) memory.

    The authors' Tornado and MOA implementations use ``>`` in the drift tests. The
    meter uses ``>=``, as Equation 5.4 of the paper does. The two differ only when
    the accuracy drop equals the bound. Their implementations also read correct
    predictions as 1. The meter uses the error convention of the existing drift
    meters in PySAD.

    The paper's experiments use ``delta=1e-7``. The meter follows the paper. The
    authors' Tornado and MOA implementations default to ``1e-6``. Both reference
    implementations start the tests after the long window fills.

    ``remove`` is not supported, because the detector decides when it forgets values.

    Args:
        short_window_size (int): The number of values in the short window, ``|Ws|`` in
            the paper. It must be less than ``long_window_size`` (Default=25).
        long_window_size (int): The number of values in the long window, ``|Wl|`` in
            the paper (Default=100).
        delta (float): The probability bound of the Hoeffding test, in (0, 1). Smaller
            values give fewer false drifts and later detections (Default=1e-7).

    Raises:
        ValueError: If ``short_window_size`` is less than 1, if ``long_window_size``
            is not larger than ``short_window_size``, or if ``delta`` is not in (0, 1).

    Attributes:
        short_window_size (int): The number of values in the short window.
        long_window_size (int): The number of values in the long window.
        delta (float): The probability bound of the Hoeffding test.
        epsilon_short (float): The Hoeffding bound of the short-window test.
        epsilon_long (float): The Hoeffding bound of the long-window test.
        num_items (int): The number of values since the last drift.
        drift_detected (bool): Whether the last update detected a drift.
    """

    __slots__ = (
        "short_window_size",
        "long_window_size",
        "delta",
        "epsilon_short",
        "epsilon_long",
        "num_items",
        "drift_detected",
        "_short_window",
        "_long_window",
        "_min_short_errors",
        "_min_long_errors",
    )

    def __init__(
        self,
        short_window_size: int = 25,
        long_window_size: int = 100,
        delta: float = 1e-7,
    ) -> None:
        if short_window_size < 1:
            raise ValueError("short_window_size must be a positive integer.")
        if long_window_size <= short_window_size:
            raise ValueError("long_window_size must be larger than short_window_size.")
        if not 0.0 < delta < 1.0:
            raise ValueError(_DELTA_RANGE_ERROR)

        self.short_window_size = short_window_size
        self.long_window_size = long_window_size
        self.delta = delta
        self.epsilon_short = _hoeffding_bound(short_window_size, delta)
        self.epsilon_long = _hoeffding_bound(long_window_size, delta)
        self.drift_detected = False
        self._reset()

    def _reset(self) -> None:
        self.num_items = 0
        self._short_window = _SlidingErrorWindow(self.short_window_size)
        self._long_window = _SlidingErrorWindow(self.long_window_size)
        self._min_short_errors = math.inf
        self._min_long_errors = math.inf

    def update(self, num: float) -> FHDDMSMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, 1 for an error and 0 for a correct prediction.

        Returns:
            object: self.
        """
        if self.drift_detected:
            self.drift_detected = False
            self._reset()

        self.num_items += 1
        self._short_window.update(num)
        self._long_window.update(num)
        if not self._long_window.is_full:
            return self

        self._min_short_errors = min(self._min_short_errors, self._short_window.num_errors)
        self._min_long_errors = min(self._min_long_errors, self._long_window.num_errors)
        short_drop = (
            self._short_window.num_errors - self._min_short_errors
        ) / self.short_window_size
        long_drop = (self._long_window.num_errors - self._min_long_errors) / self.long_window_size
        self.drift_detected = short_drop >= self.epsilon_short or long_drop >= self.epsilon_long

        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The error rate of the values in the long window.
        """
        return self._long_window.error_rate


class FHDDMSAddMeter(BaseStatistic):
    """The additive FHDDMS drift detector, which summarizes short accuracy blocks.

    Follows the Additive Stacking Fast Hoeffding Drift Detection Method of
    Pesaranghader, Viktor, and Paquet :cite:`pesaranghader2018reservoir`
    (Section 5.4). Each value is 1 for an error and 0 for a correct prediction.
    The meter groups values into blocks of ``short_window_size`` values.
    It stores one error count per block.
    The long window contains the ``stack_size`` most recent block counts.

    The meter reports a drift when the accuracy of either window falls by more
    than its Hoeffding bound::

        accuracy_drop > sqrt(ln(1 / delta) / (2 * window_size))

    The short window is tested after each complete block.
    The long window is tested after the stack fills and after each later complete block.
    ``get`` returns the error rate of the long window.

    The paper uses 1 for a correct prediction.
    The meter uses 1 for an error, as the other PySAD drift meters do.
    The meter applies the paper's accuracy test to ``1 - value``.

    The paper says that a drop must exceed the bound.
    The meter therefore uses ``>``.
    Both reference implementations also use ``>``.

    The paper does not give reset pseudocode for this method.
    The meter resets its summaries and best accuracies before the update after a drift.
    The authors' MOA implementation resets at the same point.

    The Tornado Python code starts its next summary before the first summary is full.
    This can change drift flags during the first long window.
    The meter follows the paper's complete summary blocks and the MOA implementation.

    The paper's experiments use ``delta=1e-7``.
    The meter follows the paper.
    Both reference implementations default to ``1e-6``.

    Each update takes O(1) time and O(``stack_size``) memory.
    This removes the raw short and long window storage that FHDDMS uses.

    ``remove`` is not supported because the detector decides when it forgets values.

    Args:
        short_window_size (int): The number of values in each summary, ``|Ws|`` in
            the paper (Default=25).
        stack_size (int): The number of summaries in the long window, ``m`` in the
            paper (Default=4).
        delta (float): The probability bound of the Hoeffding test, in (0, 1). Smaller
            values give fewer false drifts and later detections (Default=1e-7).

    Raises:
        ValueError: If ``short_window_size`` or ``stack_size`` is less than 1, or if
            ``delta`` is not in (0, 1).

    Attributes:
        short_window_size (int): The number of values in each summary.
        stack_size (int): The number of summaries in the long window.
        long_window_size (int): The number of values in the long window.
        delta (float): The probability bound of the Hoeffding test.
        epsilon_short (float): The Hoeffding bound of the short-window test.
        epsilon_long (float): The Hoeffding bound of the long-window test.
        num_items (int): The number of values since the last drift.
        drift_detected (bool): Whether the last update detected a drift.
    """

    __slots__ = (
        "short_window_size",
        "stack_size",
        "long_window_size",
        "delta",
        "epsilon_short",
        "epsilon_long",
        "num_items",
        "drift_detected",
        "_block_errors",
        "_block_size",
        "_blocks",
        "_long_errors",
        "_min_short_errors",
        "_min_long_errors",
    )

    def __init__(
        self,
        short_window_size: int = 25,
        stack_size: int = 4,
        delta: float = 1e-7,
    ) -> None:
        if short_window_size < 1:
            raise ValueError("short_window_size must be a positive integer.")
        if stack_size < 1:
            raise ValueError("stack_size must be a positive integer.")
        if not 0.0 < delta < 1.0:
            raise ValueError(_DELTA_RANGE_ERROR)

        self.short_window_size = short_window_size
        self.stack_size = stack_size
        self.long_window_size = short_window_size * stack_size
        self.delta = delta
        self.epsilon_short = _hoeffding_bound(short_window_size, delta)
        self.epsilon_long = _hoeffding_bound(self.long_window_size, delta)
        self.drift_detected = False
        self._reset()

    def _reset(self) -> None:
        self.num_items = 0
        self._block_errors = 0.0
        self._block_size = 0
        self._blocks: deque[float] = deque(maxlen=self.stack_size)
        self._long_errors = 0.0
        self._min_short_errors = math.inf
        self._min_long_errors = math.inf

    def update(self, num: float) -> FHDDMSAddMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, 1 for an error and 0 for a correct prediction.

        Returns:
            object: self.
        """
        if self.drift_detected:
            self.drift_detected = False
            self._reset()

        self.num_items += 1
        if self._block_size == 0 and len(self._blocks) == self.stack_size:
            self._long_errors -= self._blocks.popleft()

        self._block_errors += num
        self._block_size += 1
        self._long_errors += num

        if self._block_size < self.short_window_size:
            return self

        self._min_short_errors = min(self._min_short_errors, self._block_errors)
        short_drop = (self._block_errors - self._min_short_errors) / self.short_window_size
        self._blocks.append(self._block_errors)
        self._block_errors = 0.0
        self._block_size = 0

        long_drift = False
        if len(self._blocks) == self.stack_size:
            self._min_long_errors = min(self._min_long_errors, self._long_errors)
            long_drop = (self._long_errors - self._min_long_errors) / self.long_window_size
            long_drift = long_drop > self.epsilon_long

        self.drift_detected = short_drop > self.epsilon_short or long_drift
        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The error rate of the values in the long window.
        """
        num_values = len(self._blocks) * self.short_window_size + self._block_size
        if num_values == 0:
            return 0.0
        return self._long_errors / num_values
