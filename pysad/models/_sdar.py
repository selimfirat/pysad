"""Shared sequentially discounting autoregressive (SDAR) helper."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import toeplitz

# Added to variance when computing log loss so densities remain finite on constant series.
VARIANCE_REGULARIZATION = 1e-6


class _SDAR:
    """A univariate autoregressive model that the SDAR algorithm learns one value at a time.

    The model stores the last ``order`` values in a bounded-memory deque.
    During warm-up (fewer than ``order`` values have been seen) the model
    cannot produce a prediction, residual, or loss.

    Args:
        order (int): The number of past values to keep.
        discount (float): The discounting rate ``r`` in ``(0, 1)``.
    """

    def __init__(self, order: int, discount: float) -> None:
        self.discount = discount
        self.history: deque[float] = deque(maxlen=order)  # The last values, oldest first.
        self.mean = 0.0
        self.autocovariances: NDArray[np.float64] = np.zeros(order + 1)  # C_0, ..., C_k
        self.coefficients: NDArray[np.float64] = np.zeros(order)  # omega_1, ..., omega_k
        self.variance = 1.0

    def _prediction(self) -> float:
        past = np.array(self.history)[::-1]  # x_{t-1}, ..., x_{t-k}
        return float(self.coefficients @ (past - self.mean)) + self.mean

    def residual(self, x: float) -> float | None:
        """Returns ``x - x_hat`` under the current model, or ``None`` during warm-up."""
        if len(self.history) < len(self.coefficients):
            return None
        return x - self._prediction()

    def log_loss(self, x: float) -> float | None:
        """Returns ``-log p(x)`` under the current model, or ``None`` during warm-up."""
        if len(self.history) < len(self.coefficients):
            return None

        variance = self.variance + VARIANCE_REGULARIZATION
        return 0.5 * (math.log(2.0 * math.pi * variance) + (x - self._prediction()) ** 2 / variance)

    def update(self, x: float) -> None:
        """One SDAR step on ``x``. Stores ``x`` and updates parameters after warm-up."""
        if len(self.history) == len(self.coefficients):
            r = self.discount
            self.mean = (1.0 - r) * self.mean + r * x
            lagged = np.array([x, *reversed(self.history)]) - self.mean  # x_t, ..., x_{t-k}
            self.autocovariances = (1.0 - r) * self.autocovariances + r * lagged[0] * lagged
            # The Yule-Walker equations. Least squares gives a solution when the matrix is singular.
            self.coefficients = np.linalg.lstsq(
                toeplitz(self.autocovariances[:-1]), self.autocovariances[1:], rcond=None
            )[0]
            self.variance = (1.0 - r) * self.variance + r * (x - self._prediction()) ** 2

        self.history.append(x)
