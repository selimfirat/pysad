from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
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
        >>> _ = scaler.fit_partial(np.array([1.0, 2.0, 3.0]))
        >>> _ = scaler.fit_partial(np.array([5.0, 6.0, 7.0]))
        >>> scaler.transform_partial(np.array([3.0, 4.0, 5.0])).round(2).tolist()
        [0.0, 0.0, 0.0]
    """

    def __init__(self) -> None:
        super().__init__(-1)
        self.means_: list[AverageMeter] | None = None
        self.variances_: list[VarianceMeter] | None = None
        self._rust_engine = (
            _kernels.StandardScalerEngine()
            if _kernels.should_use_rust(None, _kernels.StandardScalerEngine)
            else None
        )

    def fit_partial(self, X: NDArray[Any]) -> StandardScaler:
        """Update the running mean and variance of each feature with X.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            StandardScaler: The scaler.
        """
        if self._rust_engine is not None:
            arr = np.asarray(X, dtype=np.float64).ravel()
            self._rust_engine.fit_partial(arr)
            if not _kernels.is_verify_mode():
                return self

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
        if self._rust_engine is not None:
            out_rs = np.asarray(
                self._rust_engine.transform_partial(np.asarray(X, dtype=np.float64).ravel()),
                dtype=np.float64,
            )
            if not _kernels.is_verify_mode():
                return out_rs
        else:
            out_rs = None

        if self.means_ is None:
            out_py = X.astype(np.float64, copy=True)
        else:
            means, variances = _require_meter_pair(self.means_, self.variances_, "StandardScaler")

            scaled = np.empty(X.size, dtype=np.float64)
            for i, (x, mean, variance) in enumerate(zip(X, means, variances, strict=True)):
                mean_value = mean.get()
                variance_value = variance.get()
                if variance_value == 0.0:
                    scaled[i] = 0.0
                else:
                    scaled[i] = (float(x) - mean_value) / math.sqrt(variance_value)
            out_py = scaled
        if out_rs is not None:
            assert np.allclose(out_rs, out_py, atol=1e-10, rtol=1e-10)
            return out_rs
        return out_py

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
        ):
            return np.asarray(
                self._rust_engine.transform_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().transform(X)

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
        ):
            if X.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_transform_batch_f32(X), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_transform_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_transform(X)

    def _init_meters(self, num_features: int) -> None:
        self.means_ = [AverageMeter() for _ in range(num_features)]
        self.variances_ = [VarianceMeter() for _ in range(num_features)]
