from __future__ import annotations

import math

from pysad import _kernels
from pysad.core.base_statistic import BaseStatistic


class DDMMeter(BaseStatistic):
    """The DDM drift detector, which watches the error rate of a stream of 0/1 errors.

    Follows the Drift Detection Method of Gama et al. :cite:`gama2004learning`
    (Section 3). Each value is 1 for an error and 0 for a correct prediction. After
    ``i`` values, the meter keeps the error rate ``p_i`` and its standard deviation
    ``s_i = sqrt(p_i * (1 - p_i) / i)``. It records ``p_min`` and ``s_min`` when
    ``p_i + s_i`` is lower than ``p_min + s_min``. It reports a warning when
    ``p_i + s_i > p_min + warning_level * s_min`` and a drift when
    ``p_i + s_i > p_min + drift_level * s_min``. ``get`` returns ``p_i``.

    As in the paper, the normal approximation and the tests apply only after more
    than ``min_num_items`` values. The update after a drift starts a new context: it
    forgets every earlier value and the recorded minimum. Each update takes O(1)
    time and memory.

    The paper uses ``>=`` in the warning and drift tests. If a context starts with
    more than ``min_num_items`` correct predictions, ``s_min`` is 0, and with ``>=``
    every later update would report a drift. The meter uses ``>``, as the river and
    MOA implementations do. With ``>``, the first error after such a run still
    reports a drift, as in the paper. The paper updates the minimum only when
    ``p_i + s_i`` is strictly lower, and the meter does the same. River also updates
    it on a tie, so the two can differ when two sums are exactly equal.

    ``remove`` is not supported, because the detector decides when it forgets values.

    Args:
        warning_level (float): The multiple of ``s_min`` in the warning test. The paper
            uses 2, a 95% confidence level (Default=2.0).
        drift_level (float): The multiple of ``s_min`` in the drift test. The paper
            uses 3, a 99% confidence level. It must be larger than ``warning_level``
            (Default=3.0).
        min_num_items (int): The number of values after which the tests start
            (Default=30).

    Raises:
        ValueError: If ``drift_level`` is not larger than ``warning_level``.

    Attributes:
        warning_level (float): The multiple of ``s_min`` in the warning test.
        drift_level (float): The multiple of ``s_min`` in the drift test.
        min_num_items (int): The number of values after which the tests start.
        num_items (int): The number of values since the last drift.
        drift_detected (bool): Whether the last update detected a drift.
        warning_detected (bool): Whether the last update detected a warning without a drift.
    """

    __slots__ = (
        "warning_level",
        "drift_level",
        "min_num_items",
        "_py_num_items",
        "_py_drift_detected",
        "_py_warning_detected",
        "_num_errors",
        "_p_min",
        "_s_min",
        "_rust_engine",
    )

    def __init__(
        self,
        warning_level: float = 2.0,
        drift_level: float = 3.0,
        min_num_items: int = 30,
    ) -> None:
        if drift_level <= warning_level:
            raise ValueError("Expected warning_level < drift_level.")

        self.warning_level = warning_level
        self.drift_level = drift_level
        self.min_num_items = min_num_items
        self._py_drift_detected = False
        self._py_warning_detected = False
        self._reset()
        self._rust_engine = (
            _kernels.DdmEngine(
                warning_level=float(warning_level),
                drift_level=float(drift_level),
                min_num_items=int(min_num_items),
            )
            if _kernels.should_use_rust(None, _kernels.DdmEngine)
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
    def drift_detected(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.drift_detected)
        return self._py_drift_detected

    @drift_detected.setter
    def drift_detected(self, value: bool) -> None:
        self._py_drift_detected = value

    @property
    def warning_detected(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.warning_detected)
        return self._py_warning_detected

    @warning_detected.setter
    def warning_detected(self, value: bool) -> None:
        self._py_warning_detected = value

    def _reset(self) -> None:
        self._py_num_items = 0
        self._num_errors = 0.0
        self._p_min = math.inf
        self._s_min = math.inf

    def update(self, num: float) -> DDMMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, 1 for an error and 0 for a correct prediction.

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.update(float(num))
            if not _kernels.is_verify_mode():
                return self

        if self._py_drift_detected:
            self._reset()

        self._py_num_items += 1
        self._num_errors += num
        if self._py_num_items <= self.min_num_items:
            self._py_drift_detected = self._py_warning_detected = False
            if self._rust_engine is not None:
                assert self._rust_engine.drift_detected == self._py_drift_detected
            return self

        p = self._num_errors / self._py_num_items
        s = math.sqrt(p * (1.0 - p) / self._py_num_items)
        if p + s < self._p_min + self._s_min:
            self._p_min, self._s_min = p, s

        self._py_drift_detected = p + s > self._p_min + self.drift_level * self._s_min
        self._py_warning_detected = (
            not self._py_drift_detected and p + s > self._p_min + self.warning_level * self._s_min
        )
        if self._rust_engine is not None:
            assert self._rust_engine.drift_detected == self._py_drift_detected
            assert self._rust_engine.warning_detected == self._py_warning_detected

        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The error rate of the values since the last drift, or 0.0
            before any value has been added.
        """
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.get())
        return self._num_errors / self._py_num_items if self._py_num_items else 0.0


class EDDMMeter(BaseStatistic):
    """The EDDM drift detector, which tracks the distance between two errors.

    Follows the Early Drift Detection Method by Baena-García et al. :cite:`baenagarcia2006early`
    (Section 3.2). The meter reads a stream of bits, in which a nonzero value is an error,
    for example a wrong prediction of a classifier. At each error, it updates the mean
    ``p`` and the standard deviation ``s`` of the distances between consecutive errors,
    and stores the largest value ``p_max + 2 * s_max`` of ``p + 2 * s``. A model that
    learns makes errors less often, so the distances grow. When the errors come more
    often again, the ratio::

        (p + 2 * s) / (p_max + 2 * s_max)

    falls. The meter reports a warning while the ratio is below ``warning_threshold``,
    and a drift when it is below ``drift_threshold``. As in the paper, the warning stays
    on until an error brings the ratio back over ``warning_threshold``. ``get`` returns
    ``p``.

    The paper searches for a drift only after ``min_num_errors`` errors, because it
    first estimates the distribution of the distances. The meter therefore starts to
    store the maximum and to test at the error number ``min_num_errors``. The paper
    leaves the other details open. The meter follows the MOA implementation of the
    authors for them: the distance is the difference of the positions of two errors, so
    two consecutive errors have distance 1, the first distance counts from the start of
    the run, and ``s`` is the population standard deviation.

    The river implementation differs in four points. It stores the maximum from the
    31st value on, and not from the error number ``min_num_errors``. It tests from the
    error number ``min_num_errors + 1``. It uses the sample standard deviation. It does
    not change the warning flag at an error that sets a new maximum or detects a drift.
    With these four changes, the drift and warning flags of the meter match river on
    the same stream. The meter has fewer false drifts than river on streams without a
    change, because it does not store a maximum from the first, noisy estimates.

    The update after a drift starts a new run: it forgets every earlier value, as the
    paper resets ``p_max`` and ``s_max``. Each update takes O(1) time and memory.

    ``remove`` is not supported, because the detector decides when it forgets values.

    Args:
        warning_threshold (float): The ratio below which a warning is reported, ``alpha``
            in the paper (Default=0.95).
        drift_threshold (float): The ratio below which a drift is reported, ``beta`` in
            the paper. It must not be larger than ``warning_threshold`` (Default=0.9).
        min_num_errors (int): The number of errors before the first test (Default=30).

    Raises:
        ValueError: If not ``0 < drift_threshold <= warning_threshold <= 1``.

    Attributes:
        warning_threshold (float): The ratio below which a warning is reported.
        drift_threshold (float): The ratio below which a drift is reported.
        min_num_errors (int): The number of errors before the first test.
        num_items (int): The number of values since the last drift.
        num_errors (int): The number of errors since the last drift.
        drift_detected (bool): Whether the last update detected a drift.
        warning_detected (bool): Whether the meter is in the warning level and the last
            update did not detect a drift.
    """

    __slots__ = (
        "warning_threshold",
        "drift_threshold",
        "min_num_errors",
        "_py_num_items",
        "_py_num_errors",
        "_py_drift_detected",
        "_py_warning_detected",
        "_last_error",
        "_mean",
        "_sum_squares",
        "_max_level",
        "_rust_engine",
    )

    def __init__(
        self,
        warning_threshold: float = 0.95,
        drift_threshold: float = 0.9,
        min_num_errors: int = 30,
    ) -> None:
        if not 0.0 < drift_threshold <= warning_threshold <= 1.0:
            raise ValueError("Expected 0 < drift_threshold <= warning_threshold <= 1.")

        self.warning_threshold = warning_threshold
        self.drift_threshold = drift_threshold
        self.min_num_errors = min_num_errors
        self._py_drift_detected = False
        self._reset()
        self._rust_engine = (
            _kernels.EddmEngine(
                warning_threshold=float(warning_threshold),
                drift_threshold=float(drift_threshold),
                min_num_errors=int(min_num_errors),
            )
            if _kernels.should_use_rust(None, _kernels.EddmEngine)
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
    def num_errors(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.num_errors)
        return self._py_num_errors

    @num_errors.setter
    def num_errors(self, value: int) -> None:
        self._py_num_errors = value

    @property
    def drift_detected(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.drift_detected)
        return self._py_drift_detected

    @drift_detected.setter
    def drift_detected(self, value: bool) -> None:
        self._py_drift_detected = value

    @property
    def warning_detected(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.warning_detected)
        return self._py_warning_detected

    @warning_detected.setter
    def warning_detected(self, value: bool) -> None:
        self._py_warning_detected = value

    def _reset(self) -> None:
        self._py_num_items = 0
        self._py_num_errors = 0
        self._py_warning_detected = False
        self._last_error = 0
        self._mean = 0.0
        self._sum_squares = 0.0
        self._max_level = 0.0

    def update(self, num: float) -> EDDMMeter:
        """Updates the statistic with the value for a timestep.

        Args:
            num (float): The incoming value, for which the statistic is used.

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.update(float(num))
            if not _kernels.is_verify_mode():
                return self

        if self._py_drift_detected:
            self._py_drift_detected = False
            self._reset()

        self._py_num_items += 1
        if not num:
            return self

        self._py_num_errors += 1
        distance = self._py_num_items - self._last_error
        self._last_error = self._py_num_items
        delta = distance - self._mean
        self._mean += delta / self._py_num_errors
        self._sum_squares += delta * (distance - self._mean)
        if self._py_num_errors < self.min_num_errors:
            return self

        level = self._mean + 2.0 * math.sqrt(self._sum_squares / self._py_num_errors)
        self._max_level = max(self._max_level, level)
        ratio = level / self._max_level
        self._py_drift_detected = ratio < self.drift_threshold
        self._py_warning_detected = not self._py_drift_detected and ratio < self.warning_threshold
        if self._rust_engine is not None:
            assert self._rust_engine.drift_detected == self._py_drift_detected
            assert self._rust_engine.warning_detected == self._py_warning_detected

        return self

    def get(self) -> float:
        """Method to obtain the tracked statistic.

        Returns:
            float: The mean distance between two errors since the last drift, or 0.0
            before the first error.
        """
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.get())
        return self._mean
