from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad.core.base_transformer import BaseTransformer
from pysad.statistics import AverageMeter, VarianceMeter
from pysad.transform.preprocessing._scaler_utils import (
    _require_meter_pair,
    _update_meter_pair,
)


class StandardScaler(BaseTransformer):
    """Scale each feature to zero mean and unit variance with running statistics.

    Keep one AverageMeter and one VarianceMeter per feature, so memory stays constant as the
    stream grows: it grows with the number of features, not with the number of instances.
    fit_partial updates both meters with the next instance, then transform_partial subtracts
    the running mean and divides by the running standard deviation.

    A constant feature has zero variance, so its running standard deviation is zero and every
    scaled value of that feature is zero. Before fit_partial is called, transform_partial
    returns the input unchanged because no statistics exist yet.

    fit_partial learns from the instance, then transform_partial scales it with the updated
    statistics. The first instance of each feature has zero variance, so it scales to zero.

    Attributes:
        means_ (list[AverageMeter] or None): The running mean of each feature. None until the first fit_partial call.
        variances_ (list[VarianceMeter] or None): The running variance of each feature. None until the first fit_partial call.

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> for x in ([1.0, 10.0], [3.0, 30.0]):
        ...     scaled = scaler.fit_transform_partial(np.array(x))
        >>> scaled.tolist()
        [1.0, 1.0]
        >>> scaler.transform_partial(np.array([2.0, 20.0])).tolist()
        [0.0, 0.0]
    """

    def __init__(self) -> None:
        super().__init__(-1)
        self.means_: list[AverageMeter] | None = None
        self.variances_: list[VarianceMeter] | None = None

    def fit_partial(self, X: NDArray[Any]) -> StandardScaler:
        """Update the running mean and variance of each feature with X.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            StandardScaler: The scaler.
        """
        if self.means_ is None:
            self._init_meters(X.size)

        means, variances = _require_meter_pair(self.means_, self.variances_, "StandardScaler")
        _update_meter_pair(means, variances, X)

        return self

    def transform_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scale X with the running mean and standard deviation of each feature.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            np.float64 array of shape (num_features,): Scaled features. A constant feature scales to zero.
        """
        if self.means_ is None:
            return X.astype(np.float64, copy=True)

        means, variances = _require_meter_pair(self.means_, self.variances_, "StandardScaler")

        scaled = np.empty(X.size, dtype=np.float64)
        for i, (x, mean, variance) in enumerate(zip(X, means, variances, strict=True)):
            mean_value = mean.get()
            variance_value = variance.get()
            if variance_value == 0.0:
                scaled[i] = 0.0
            else:
                scaled[i] = (float(x) - mean_value) / math.sqrt(variance_value)

        return scaled

    def _init_meters(self, num_features: int) -> None:
        self.means_ = [AverageMeter() for _ in range(num_features)]
        self.variances_ = [VarianceMeter() for _ in range(num_features)]
