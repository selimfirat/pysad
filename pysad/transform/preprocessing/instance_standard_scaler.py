from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_transformer import BaseTransformer


class InstanceStandardScaler(BaseTransformer):
    """Scale each feature vector to zero mean and unit standard deviation.

    Compute the mean and standard deviation across the features of each instance.
    Subtract the mean, then divide by the standard deviation.
    Constant finite vectors have zero variance and return zeros, including one-feature inputs.
    The scaler learns nothing from previous instances.

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.preprocessing import InstanceStandardScaler
        >>> InstanceStandardScaler().transform_partial(np.array([1.0, 2.0, 3.0])).round(2).tolist()
        [-1.22, 0.0, 1.22]
    """

    def __init__(self) -> None:
        super().__init__(-1)
        self._rust_engine = (
            _kernels.InstanceStandardScalerEngine()
            if _kernels.should_use_rust(None, _kernels.InstanceStandardScalerEngine)
            else None
        )

    def fit_partial(self, X: NDArray[Any]) -> InstanceStandardScaler:
        """Return the scaler without learning from the input.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            InstanceStandardScaler: The scaler.
        """
        return self

    def transform_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scale one feature vector across its features.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            np.float64 array of shape (num_features,): Scaled features, or zeros for a constant finite vector.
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

        if X.size and np.isfinite(X[0]) and (X == X[0]).all():
            out_py = np.zeros_like(X, dtype=np.float64)
        else:
            X_mean = X.mean()
            X_std = X.std()
            out_py = np.asarray((X - X_mean) / X_std, dtype=np.float64)

        if out_rs is not None:
            assert np.allclose(out_rs, out_py, atol=1e-10, rtol=1e-10, equal_nan=True)
            return out_rs
        return out_py

    def fit(self, X: NDArray[Any]) -> InstanceStandardScaler:
        """Return the scaler without learning from the input."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scale each row of a 2-D feature batch to zero mean and unit standard deviation."""
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and X.shape[0] > 0
            and X.shape[1] > 0
        ):
            return np.asarray(
                self._rust_engine.transform_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        if isinstance(X, np.ndarray) and X.ndim == 2:
            if X.shape[0] == 0 or X.shape[1] == 0:
                return np.empty(X.shape, dtype=np.float64)
            const_finite = np.isfinite(X[:, 0]) & (X == X[:, :1]).all(axis=1)
            if const_finite.all():
                return np.zeros(X.shape, dtype=np.float64)
            if not const_finite.any():
                means = X.mean(axis=1, keepdims=True)
                stds = X.std(axis=1, keepdims=True)
                return np.asarray((X - means) / stds, dtype=np.float64)
            out = np.zeros(X.shape, dtype=np.float64)
            sub = X[~const_finite]
            means = sub.mean(axis=1, keepdims=True)
            stds = sub.std(axis=1, keepdims=True)
            out[~const_finite] = (sub - means) / stds
            return out
        return super().transform(X)

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scale each row of a 2-D feature batch to zero mean and unit standard deviation."""
        return self.transform(X)
