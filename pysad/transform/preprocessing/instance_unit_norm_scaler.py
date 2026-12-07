from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad.core.base_transformer import BaseTransformer


class InstanceUnitNormScaler(BaseTransformer):
    """Scales each feature vector to unit norm.

    A vector with zero norm is returned unchanged.

    Args:
        pow (float): The order of the norm. ``pow=2`` gives the Euclidean norm (Default=2).

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.preprocessing import InstanceUnitNormScaler
        >>> scaler = InstanceUnitNormScaler()
        >>> scaler.fit_transform_partial(np.array([3.0, 4.0])).tolist()
        [0.6, 0.8]
        >>> InstanceUnitNormScaler(pow=1).transform_partial(np.array([1.0, 3.0])).tolist()
        [0.25, 0.75]
    """

    def __init__(self, pow: float = 2) -> None:
        super().__init__(-1)
        self.pow = pow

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
        X_norm = np.linalg.norm(X, ord=self.pow)
        if X_norm == 0:
            return X.astype(np.float64)

        scaled: NDArray[Any] = X / X_norm
        return scaled

    def fit(self, X: NDArray[Any]) -> InstanceUnitNormScaler:
        """Returns the scaler unchanged without iterating the batch."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scales each row of a 2-D feature batch to unit norm."""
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
