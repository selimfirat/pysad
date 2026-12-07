from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float, _int_at_least, check_univariate


class PEWMA(BaseModel):
    r"""Probabilistic exponentially weighted moving average (PEWMA) :cite:`carter2012probabilistic`.

    PEWMA keeps exponentially weighted moving averages :math:`s_1` of the values and :math:`s_2` of their squares.
    These give the mean estimate :math:`\hat{X}_t = s_1` and standard deviation estimate :math:`\hat{\sigma}_t = \sqrt{s_2 - s_1^2}`.
    For each value :math:`X_t`, it computes :math:`Z_t = (X_t - \hat{X}_t) / \hat{\sigma}_t`.
    It then computes the probability density :math:`P_t = e^{-Z_t^2 / 2} / \sqrt{2 \pi}`.
    It updates both averages with the weight

    .. math::

        \alpha_t = 1 - 1/t \text{ for } t \le T, \qquad \alpha_t = (1 - \beta P_t) \alpha \text{ for } t > T,

    as in :math:`s_1 \leftarrow \alpha_t s_1 + (1 - \alpha_t) X_t`.
    During the training period of :math:`T` values, :math:`s_1` is the exact mean of the values.
    The average :math:`s_2` is the exact mean of their squares.
    After training, a likely value gets a small weight :math:`\alpha_t`.
    It moves the estimates more than an unlikely value.
    With ``beta=0``, the model is an EWMA with the weight :math:`\alpha`.
    The model keeps two numbers, so its memory is fixed and one call costs O(1).
    It takes no ``random_state``, because it draws no random numbers.

    The model scores each value as :math:`|Z_t|` with the estimates before it fits that value.

    Deviations from the paper:

    - The paper raises an alert when :math:`P_t` is below a threshold. The model returns :math:`|Z_t|`, which ranks values in the same order as :math:`-P_t`. A higher score is more anomalous. The alert threshold :math:`\tau` corresponds to a score threshold of :math:`\sqrt{-2 \ln(\tau \sqrt{2 \pi})}`.
    - The paper does not define :math:`Z_t` when :math:`\hat{\sigma}_t = 0`. This occurs before the second value or on a constant stream. The model then uses :math:`Z_t = 0`. The value scores 0 and gets the largest probability :math:`P_t`. Rounding can make :math:`s_2 - s_1^2` slightly negative. The model then uses :math:`\hat{\sigma}_t = 0`.

    Args:
        alpha (float): The weight :math:`\alpha` of the previous averages after the training period, in [0, 1] (Default=0.99).
        beta (float): The probability weight :math:`\beta` in :math:`\alpha_t`, in [0, 1]. With 0, the model is an EWMA (Default=1.0).
        training_period (int): The number :math:`T` of first values whose averages are exact means. It must be at least 1 (Default=14).

    Raises:
        ValueError: If ``alpha`` or ``beta`` is not in [0, 1], or ``training_period`` is less than 1.
    """

    __bibtex__: ClassVar[str | None] = """
@inproceedings{carter2012probabilistic,
  title={Probabilistic reasoning for streaming anomaly detection},
  author={Carter, Kevin M and Streilein, William W},
  booktitle={2012 IEEE Statistical Signal Processing Workshop (SSP)},
  pages={377--380},
  year={2012},
  doi={10.1109/SSP.2012.6319708}
}
"""

    def __init__(self, alpha: float = 0.99, beta: float = 1.0, training_period: int = 14) -> None:
        self.alpha = _finite_float(alpha, "alpha")
        self.beta = _finite_float(beta, "beta")
        for name, value in (("alpha", self.alpha), ("beta", self.beta)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        self.training_period = _int_at_least(training_period, "training_period", 1)

        self._py_count = 0
        self._py_s1 = 0.0
        self._py_s2 = 0.0
        self._rust_engine = (
            _kernels.PewmaEngine(
                alpha=self.alpha,
                beta=self.beta,
                training_period=self.training_period,
            )
            if _kernels.should_use_rust(None, _kernels.PewmaEngine)
            else None
        )

    @property
    def count_(self) -> int:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return int(self._rust_engine.count)
        return self._py_count

    @count_.setter
    def count_(self, value: int) -> None:
        self._py_count = value

    @property
    def s1_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.s1)
        return self._py_s1

    @s1_.setter
    def s1_(self, value: float) -> None:
        self._py_s1 = value

    @property
    def s2_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.s2)
        return self._py_s2

    @s2_.setter
    def s2_(self, value: float) -> None:
        self._py_s2 = value

    def _sync_from_rust(self) -> None:
        if self._rust_engine is not None:
            self._py_count = int(self._rust_engine.count)
            self._py_s1 = float(self._rust_engine.s1)
            self._py_s2 = float(self._rust_engine.s2)

    def _z(self, x: float) -> float:
        """The z-score of ``x`` with the current estimates, 0 if the standard deviation is 0."""
        variance = self._py_s2 - self._py_s1**2
        return (x - self._py_s1) / math.sqrt(variance) if variance > 0.0 else 0.0

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> PEWMA:
        """Updates the averages with the next value.

        Args:
            X (np.float64 array of shape (1,)): The value to fit. This model is univariate.
            y (int): The model ignores this label (Default=None).

        Returns:
            object: The model itself.
        """
        x = check_univariate(X, "PEWMA")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels.is_verify_mode():
                return self

        self._py_count += 1
        if self._py_count <= self.training_period:
            weight = 1.0 - 1.0 / self._py_count
        else:
            p = math.exp(-(self._z(x) ** 2) / 2.0) / math.sqrt(2.0 * math.pi)
            weight = (1.0 - self.beta * p) * self.alpha

        self._py_s1 = weight * self._py_s1 + (1.0 - weight) * x
        self._py_s2 = weight * self._py_s2 + (1.0 - weight) * x**2

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the value with the current estimates, without changing the model.

        Args:
            X (np.float64 array of shape (1,)): The value to score. This model is univariate.

        Returns:
            float: The absolute z-score :math:`|Z_t|` of the value. It is 0 while the
                standard deviation is 0. Higher scores represent more anomalous instances.
        """
        x = check_univariate(X, "PEWMA")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels.is_verify_mode():
                return s_rs
            s_py = abs(self._z(x))
            assert abs(s_rs - s_py) <= 1e-10, f"PEWMA verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return abs(self._z(x))

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        x = check_univariate(X, "PEWMA")
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.fit_score_scalar(x))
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
                out = self._rust_engine.fit_score_batch_f32(X)
            else:
                arr = np.asarray(X, dtype=np.float64)
                out = self._rust_engine.fit_score_batch(arr)
            self._sync_from_rust()
            return np.asarray(out, dtype=np.float64)
        return super().fit_score(X, y)
