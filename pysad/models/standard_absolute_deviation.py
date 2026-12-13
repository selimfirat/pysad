from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel
from pysad.statistics.basic import VarianceMeter
from pysad.statistics.quantiles import MedianMeter
from pysad.statistics.running_statistic import RunningStatistic
from pysad.utils.validation import check_univariate


class StandardAbsoluteDeviation(BaseModel):
    """Scores each value by its deviation from a mean or median, divided by the running standard deviation.

    This model is based on the 3-Sigma rule described in :cite:`hochenbaum2017automatic`.

    This is a streaming standard-deviation score component, not the paper's
    S-ESD method. It does not apply STL decomposition or generalized ESD
    internally. Use :class:`pysad.models.SeasonalESD` for the paper's
    modified-STL plus standard ESD detector.

    If the standard deviation is 0, the model divides by 1e-10 instead, so that a value off the
    mean or median gets a large finite score.

    Args:
        subtracted_statistic (str): The statistic to be subtracted for scoring. It is either "mean" or "median". (Default="mean").
        absolute (bool): Whether to output score's absolute value. (Default=True).
        window_size (int): Number of recent values used for the median when ``subtracted_statistic="median"``. Must be at least 1 (Default=500). The variance remains a running statistic over all fitted values. This parameter has no effect when ``subtracted_statistic="mean"``.

    Raises:
        ValueError: If ``window_size`` is less than 1 or ``subtracted_statistic`` is not "mean" or "median".

    Examples:
        >>> import numpy as np
        >>> from pysad.models import StandardAbsoluteDeviation
        >>> model = StandardAbsoluteDeviation()
        >>> for x in [1.0, 2.0, 1.0, 2.0, 10.0]:
        ...     score = model.fit_score_partial(np.array([x]))
        ...     print(round(score, 4))
        0.0
        10000000000.0
        1.0
        1.4142
        17.0
    """

    def __init__(
        self,
        subtracted_statistic: str = "mean",
        absolute: bool = True,
        window_size: int = 500,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")

        self.subtracted_statistic = subtracted_statistic
        self.absolute = absolute
        self.variance_meter = VarianceMeter()
        self.window_size = window_size
        self.sub_meter: RunningStatistic | None = None

        if subtracted_statistic == "median":
            self.sub_meter = RunningStatistic(MedianMeter, window_size=window_size)
        elif subtracted_statistic != "mean":
            raise ValueError("Unknown subtracted_statistic value! Please choose median or mean.")

        self._rust_engine = (
            _kernels.SadEngine(
                window_size=int(window_size),
                use_median=(subtracted_statistic == "median"),
                absolute=bool(absolute),
            )
            if _kernels.should_use_rust(None, _kernels.SadEngine)
            else None
        )

    def fit_partial(
        self, X: NDArray[np.float64], y: int | None = None
    ) -> StandardAbsoluteDeviation:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (1,)): The instance to fit. Note that this model is univariate.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        val = check_univariate(X, "StandardAbsoluteDeviation")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(val)
            if not _kernels.is_verify_mode():
                return self

        self.variance_meter.update(val)
        if self.sub_meter is not None:
            self.sub_meter.update(val)

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (1,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
        val = check_univariate(X, "StandardAbsoluteDeviation")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(val))
            if not _kernels.is_verify_mode():
                return s_rs
        else:
            s_rs = None

        if self.variance_meter.count == 0:
            s_py = 0.0
        else:
            sub = self.variance_meter.mean if self.sub_meter is None else self.sub_meter.get()
            dev = self.variance_meter.get() ** 0.5
            score = (val - sub) / (dev if dev > 0 else 1e-10)
            s_py = float(abs(score) if self.absolute else score)
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"SAD verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        val = check_univariate(X, "StandardAbsoluteDeviation")
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_score_scalar(val))
        return super().fit_score_partial(X, y)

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
            arr = np.asarray(X, dtype=np.float64)
            return np.asarray(self._rust_engine.fit_score_batch(arr), dtype=np.float64)
        return super().fit_score(X, y)
