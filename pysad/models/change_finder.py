from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.models._sdar import _SDAR
from pysad.models._sdar import VARIANCE_REGULARIZATION as VARIANCE_REGULARIZATION
from pysad.utils.validation import _finite_float, _int_at_least, check_univariate


class ChangeFinder(BaseModel):
    """Scores outliers and change points in a univariate stream with two autoregressive models
    that the SDAR algorithm learns online :cite:`takeuchi2006unifying`.

    The model learns an autoregressive (AR) model of order ``k`` with the sequentially
    discounting AR (SDAR) algorithm. For each value ``x_t``, SDAR updates the mean
    ``mu = (1 - r) mu + r x_t`` and the autocovariances ``C_j = (1 - r) C_j + r
    (x_t - mu)(x_{t-j} - mu)`` for ``j = 0, ..., k``, solves the Yule-Walker equations
    for the AR coefficients ``omega``, and updates the variance ``sigma^2 = (1 - r)
    sigma^2 + r (x_t - x_hat_t)^2`` with the prediction ``x_hat_t = sum_i omega_i
    (x_{t-i} - mu) + mu``. A larger ``discount`` ``r`` forgets the past faster.

    ChangeFinder runs in two stages:

    1. The outlier score of ``x_t`` is its logarithmic loss ``-log p(x_t | x_{t-1},
       ..., x_{t-k})`` under the first AR model before it learns ``x_t``.
    2. The moving average ``y_t`` of the last ``window_size`` outlier scores goes to
       a second AR model. The change point score of ``x_t`` is the moving average of
       the last ``window_size`` logarithmic losses of ``y`` under the second model.

    Higher scores are more anomalous. The outlier score is 0.0 for the first ``order``
    values, and the change point score is 0.0 for the first ``2 * (order + window_size - 1)``
    values.

    The implementation differs from the paper as follows:

    - The model takes a univariate series. The paper also defines SDAR for vectors.
    - The paper does not give the initial parameters. Each AR model starts with
      ``mu = 0``, ``C_j = 0``, ``omega = 0`` and ``sigma^2 = 1``, which fits a series
      of about unit scale, such as a min-max scaled series.
    - An AR model only stores the first ``order`` values that it gets, because SDAR
      needs ``order`` past values to learn and to score a value.
    - The model solves the Yule-Walker equations with least squares, so that it gets
      coefficients when the autocovariance matrix is singular, for example on a constant
      series.
    - The model adds ``1e-6`` to the variance when it computes a density, so that the
      logarithmic loss stays finite on a constant series.
    - Both AR models share one ``order`` and one ``discount``. The paper lets the two
      models use different orders, and its experiments use 2 and 3.
    - The default ``discount=0.01`` differs from the ``r = 0.02`` of the paper's
      experiments.
    - Both AR models share one ``window_size``. The paper lets the two models use
      different window sizes.
    - The scores are 0.0 during warm-up. Eq. (3) of the paper fills the warm-up with
      dummy values instead.

    Bounded memory: the model keeps only the last ``window_size - 1`` outlier scores
    and change point scores in deques with ``maxlen``, so the memory usage is constant
    and independent of the stream length.

    Args:
        order (int): The order ``k`` of both AR models (Default=1).
        discount (float): The discounting rate ``r`` of both AR models, in ``(0, 1)``.
            The weight of a value decays by ``1 - r`` with each later value
            (Default=0.01).
        window_size (int): The width ``T`` of both moving averages (Default=5).
        change_point (bool): Whether to return the change point score. If False, the
            model returns the outlier score (Default=True).

    Raises:
        ValueError: If ``discount`` is not in ``(0, 1)``, or ``order`` or ``window_size``
            is less than 1.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import ChangeFinder
        >>> rng = np.random.default_rng(0)
        >>> model = ChangeFinder(order=1, discount=0.1, window_size=4)
        >>> _ = model.fit_score(rng.normal(0.0, 0.1, size=(20, 1)))
        >>> model.score_partial(np.array([5.0])) > model.score_partial(np.array([0.0]))
        True
    """

    def __init__(
        self,
        order: int = 1,
        discount: float = 0.01,
        window_size: int = 5,
        change_point: bool = True,
    ) -> None:
        self.order = _int_at_least(order, "order", 1)
        self.discount = _finite_float(discount, "discount")
        if not 0.0 < self.discount < 1.0:
            raise ValueError(f"discount must be in (0, 1), got {self.discount}.")
        self.window_size = _int_at_least(window_size, "window_size", 1)
        self.change_point = change_point
        self._outlier_model = _SDAR(self.order, self.discount)
        self._change_model = _SDAR(self.order, self.discount)
        # The last window_size - 1 scores of each stage, which a moving average adds to the newest score.
        self._outlier_scores: deque[float] = deque(maxlen=self.window_size - 1)
        self._change_scores: deque[float] = deque(maxlen=self.window_size - 1)
        self._rust_engine = (
            _kernels.ChangeFinderEngine(
                order=int(self.order),
                discount=float(self.discount),
                window_size=int(self.window_size),
                change_point=bool(self.change_point),
            )
            if _kernels.should_use_rust(None, _kernels.ChangeFinderEngine)
            else None
        )

    def _losses(self, x: float) -> tuple[float | None, float | None, float | None]:
        """Returns the outlier score of ``x``, its moving average and the log loss of the average under the second model, each None until it is defined."""
        outlier = self._outlier_model.log_loss(x)
        if outlier is None or len(self._outlier_scores) < self.window_size - 1:
            return outlier, None, None

        smoothed = (sum(self._outlier_scores) + outlier) / self.window_size
        return outlier, smoothed, self._change_model.log_loss(smoothed)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> ChangeFinder:
        """Updates both AR models with the next value.

        The model accepts one instance at a time. During warm-up (before enough
        values have been seen) the outlier and change point scores are 0.0.

        After the model has stored ``order`` values it begins producing non-zero
        outlier scores. After ``2 * (order + window_size - 1)`` values the change
        point scores also become non-zero.

        The bounded-memory contract ensures the number of stored outlier scores and
        change point scores never exceeds ``window_size - 1`` each; older scores are
        dropped automatically.

        Args:
            X (np.float64 array of shape (1,)):
                The next univariate value.

            y (int):
                Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        x = check_univariate(X, "ChangeFinder")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels._verify_active:
                return self
        return self._fit_scalar_py(x)

    def _fit_scalar_py(self, x: float) -> ChangeFinder:
        outlier, smoothed, change = self._losses(x)
        self._outlier_model.update(x)
        if outlier is not None:
            self._outlier_scores.append(outlier)
        if smoothed is not None:
            self._change_model.update(smoothed)
        if change is not None:
            self._change_scores.append(change)
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the next value under the current AR models.

        During warm-up (before enough values have been stored) the outlier score is
        0.0 and the change point score is 0.0. Higher scores represent more anomalous
        values.

        The outlier score is returned when ``change_point`` is False. When
        ``change_point`` is True the change point score is returned, which is 0.0
        until ``window_size - 1`` change point scores have been accumulated.

        The bounded-memory contract ensures the model's memory usage is constant:
        only the last ``window_size - 1`` scores of each stage are kept; older scores
        are dropped automatically.

        Args:
            X (np.float64 array of shape (1,)):
                The next univariate value. Higher scores represent more anomalous values.

        Returns:
            float: The change point score of ``X``, or its outlier score if
                ``change_point`` is False.
        """
        x = check_univariate(X, "ChangeFinder")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_scalar_py(x)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"ChangeFinder verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_scalar_py(x)

    def _score_scalar_py(self, x: float) -> float:
        outlier, _, change = self._losses(x)
        if not self.change_point:
            return 0.0 if outlier is None else outlier
        if change is None or len(self._change_scores) < self.window_size - 1:
            return 0.0
        return (sum(self._change_scores) + change) / self.window_size

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one value in prequential order."""
        x = check_univariate(X, "ChangeFinder")
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(x))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> ChangeFinder:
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
