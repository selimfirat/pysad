from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.models._sdar import _SDAR
from pysad.utils.validation import _finite_float, _int_at_least, check_univariate


class StreamingAutoregressiveDetector(BaseModel):
    """Scores each value of a univariate stream by its forecasting residual from a streaming autoregressive model :cite:`takeuchi2006unifying`.

    The model learns an autoregressive (AR) model of order ``k`` with the sequentially discounting AR (SDAR) algorithm.
    For each value ``x_t``, SDAR updates the mean ``mu = (1 - r) mu + r x_t`` and the
    autocovariances ``C_j = (1 - r) C_j + r (x_t - mu)(x_{t-j} - mu)`` for ``j = 0, ..., k``,
    solves the Yule-Walker equations for the AR coefficients ``omega``, and updates the
    variance ``sigma^2 = (1 - r) sigma^2 + r (x_t - x_hat_t)^2`` with the prediction
    ``x_hat_t = sum_i omega_i (x_{t-i} - mu) + mu``. A larger ``discount`` ``r`` forgets the past faster.

    The anomaly score of ``x_t`` is the absolute forecasting residual ``|x_t - x_hat_t|`` computed
    before the model learns ``x_t``. Higher scores are more anomalous. The score is 0.0 for the first
    ``order`` values until the model has enough history to forecast.

    The implementation differs from the paper as follows:

    - The model takes a univariate series. The paper also defines SDAR for vectors.
    - The paper does not give the initial parameters. The model starts with ``mu = 0``,
      ``C_j = 0``, ``omega = 0`` and ``sigma^2 = 1``, which fits a series of about unit scale,
      such as a min-max scaled series.
    - The model solves the Yule-Walker equations with least squares, so that it gets coefficients
      when the autocovariance matrix is singular, for example on a constant series.
    - The paper's outlier score is the logarithmic loss ``-log p(x_t)``. This model returns the
      absolute residual ``|x_t - x_hat_t|``, which ranks values in the same order as the loss under
      a Gaussian assumption with constant variance. The loss and the residual differ by a monotonic
      transformation when the variance is constant; here the variance is also tracked but the score
      uses the simpler residual for interpretability.
    - The scores are 0.0 during the warm-up. The paper fills the warm-up with dummy values instead.

    Args:
        order (int): The order ``k`` of the AR model (Default=1).
        discount (float): The discounting rate ``r`` of the AR model, in ``(0, 1)``. The weight of a
            value decays by ``1 - r`` with each later value (Default=0.01).

    Raises:
        ValueError: If ``discount`` is not in ``(0, 1)``, or ``order`` is less than 1.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import StreamingAutoregressiveDetector
        >>> rng = np.random.default_rng(0)
        >>> model = StreamingAutoregressiveDetector(order=2, discount=0.05)
        >>> _ = model.fit_score(rng.normal(0.0, 0.1, size=(40, 1)))
        >>> model.score_partial(np.array([5.0])) > model.score_partial(np.array([0.0]))
        True
    """

    def __init__(
        self,
        order: int = 1,
        discount: float = 0.01,
    ) -> None:
        self.order = _int_at_least(order, "order", 1)
        self.discount = _finite_float(discount, "discount")
        if not 0.0 < self.discount < 1.0:
            raise ValueError(f"discount must be in (0, 1), got {self.discount}.")

        self._model = _SDAR(self.order, self.discount)
        self._rust_engine = (
            _kernels.StreamingAutoregressiveEngine(
                order=int(self.order),
                discount=float(self.discount),
            )
            if _kernels.should_use_rust(None, _kernels.StreamingAutoregressiveEngine)
            else None
        )

    def fit_partial(
        self, X: NDArray[np.float64], y: int | None = None
    ) -> StreamingAutoregressiveDetector:
        """Updates the AR model with the next value.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        x = check_univariate(X, "StreamingAutoregressiveDetector")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels._verify_active:
                return self
        self._model.update(x)
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the next value by its absolute forecasting residual under the current AR model.

        Args:
            X (np.float64 array of shape (1,)): The next univariate value. Higher scores represent more anomalous values.

        Returns:
            float: The absolute forecasting residual of ``X``, or 0.0 until the model has enough history.
        """
        x = check_univariate(X, "StreamingAutoregressiveDetector")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels._verify_active:
                return s_rs
            residual = self._model.residual(x)
            s_py = 0.0 if residual is None else abs(residual)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"StreamingAutoregressiveDetector verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        residual = self._model.residual(x)
        return 0.0 if residual is None else abs(residual)

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one value in prequential order."""
        x = check_univariate(X, "StreamingAutoregressiveDetector")
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(x))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> StreamingAutoregressiveDetector:
        """Fits a univariate batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a univariate batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a univariate batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
