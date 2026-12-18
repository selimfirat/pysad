from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_transformer import BaseTransformer


class InstanceUnitNormScaler(BaseTransformer):
    """Scales each feature vector to unit norm.

    A vector with zero norm is returned unchanged.

    Args:
        pow (float): The order of the norm. ``pow=2`` gives the Euclidean norm (Default=2).

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.preprocessing import InstanceUnitNormScaler
        >>> InstanceUnitNormScaler().transform_partial(np.array([1.0, 2.0, 3.0])).round(2).tolist()
        [0.27, 0.53, 0.8]
    """

    def __init__(self, pow: float = 2) -> None:
        super().__init__(-1)
        self.pow = pow
        use_rust = (
            isinstance(pow, (int, float, np.number))
            and not isinstance(pow, bool)
            and not math.isnan(float(pow))
            and _kernels.should_use_rust(None, _kernels.InstanceUnitNormScalerEngine)
        )
        self._rust_engine = (
            _kernels.InstanceUnitNormScalerEngine(pow=float(pow)) if use_rust else None
        )

    def fit_partial(self, X: NDArray[Any]) -> InstanceUnitNormScaler:
        """Fits particular (next) timestep's features to train the scaler.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            object: self.
        """
        return self

    def transform_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scales particular (next) timestep's vector.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            np.float64 array of shape (num_features,): Scaled feature vector.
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

        X_norm = np.linalg.norm(X, ord=self.pow)
        if X_norm == 0:
            out_py = X.astype(np.float64)
        else:
            out_py = np.asarray(X / X_norm, dtype=np.float64)

        if out_rs is not None:
            assert np.allclose(out_rs, out_py, atol=1e-10, rtol=1e-10, equal_nan=True)
            return out_rs
        return out_py

    def fit(self, X: NDArray[Any]) -> InstanceUnitNormScaler:
        """Returns the scaler unchanged without iterating the batch."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scales each row of a 2-D feature batch to unit norm."""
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
            norms = np.linalg.norm(X, ord=self.pow, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return np.asarray(X / norms, dtype=np.float64)
        return super().transform(X)

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scales each row of a 2-D feature batch to unit norm."""
        return self.transform(X)
