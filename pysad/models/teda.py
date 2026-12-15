from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel


class TEDA(BaseModel):
    r"""Typicality and eccentricity data analytics (TEDA) :cite:`angelov2014anomaly`.

    TEDA keeps the number of points :math:`k`, the recursive mean :math:`\mu_k` and the recursive variance :math:`\sigma_k^2` of the stream, with the Euclidean distance:

    .. math::

        \mu_k = \frac{k - 1}{k} \mu_{k-1} + \frac{x_k}{k}, \qquad
        \sigma_k^2 = \frac{k - 1}{k} \sigma_{k-1}^2 + \frac{\lVert x_k - \mu_k \rVert^2}{k - 1}.

    The eccentricity of a point :math:`x` is :math:`\xi_k(x) = 1/k + \lVert \mu_k - x \rVert^2 / (k \sigma_k^2)`. The paper flags :math:`x` when the normalized eccentricity :math:`\xi_k(x) / 2` is above :math:`(m^2 + 1) / (2k)`. The model keeps no window and no sample, so its memory is fixed and one call costs O(num_features). It takes no ``random_state``, because it draws no random numbers.

    As in the paper, the score of :math:`x` uses the statistics that include :math:`x`. ``score_partial`` computes them without changing the model.

    Deviations from the paper:

    - The model returns :math:`\lVert x - \mu_k \rVert^2 / \sigma_k^2` instead of the normalized eccentricity. The paper threshold changes with :math:`k`, so the normalized eccentricities of two points are not comparable. The returned score is above :math:`m^2` exactly when the paper flags the point, so the paper's rule with :math:`m = 3` is the fixed threshold 9.
    - The paper divides by zero when :math:`\sigma_k^2 = 0`, for example at the first point or on a constant stream. The model scores such a point 0.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import TEDA
        >>> model = TEDA()
        >>> for x in [1.0, 2.0, 3.0, 10.0]:
        ...     score = model.fit_score_partial(np.array([x]))
        ...     print(round(score, 4))
        0.0
        1.0
        1.5
        2.88
    """

    __bibtex__: ClassVar[str | None] = """
@inproceedings{angelov2014anomaly,
  title={Anomaly Detection Based on Eccentricity Analysis},
  author={Angelov, Plamen},
  booktitle={2014 IEEE Symposium on Evolving and Autonomous Learning Systems (EALS)},
  pages={1--8},
  year={2014},
  doi={10.1109/EALS.2014.7009497}
}
"""
    _detector_doc: ClassVar[tuple[str, str, str] | None] = (
        "Eccentricity from the recursive mean and variance :cite:`angelov2014anomaly`",
        "Nothing",
        "Fixed: the count, the mean and the variance",
    )
    _has_decision_rule: ClassVar[bool] = True

    def __init__(self) -> None:
        self._py_count = 0
        self._py_mean: NDArray[np.float64] | float = 0.0
        self._py_variance = 0.0
        self._rust_engine = (
            _kernels.TedaEngine()
            if _kernels.should_use_rust(None, _kernels.TedaEngine)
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
    def variance_(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.variance)
        return self._py_variance

    @variance_.setter
    def variance_(self, value: float) -> None:
        self._py_variance = value

    @property
    def mean_(self) -> NDArray[np.float64] | float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            if self._rust_engine.count == 0:
                return 0.0
            return np.asarray(self._rust_engine.mean, dtype=np.float64)
        return self._py_mean

    @mean_.setter
    def mean_(self, value: NDArray[np.float64] | float) -> None:
        self._py_mean = value

    def _sync_from_rust(self) -> None:
        if self._rust_engine is not None:
            self._py_count = int(self._rust_engine.count)
            self._py_variance = float(self._rust_engine.variance)

    def _updated(self, X: NDArray[np.float64]) -> tuple[int, NDArray[np.float64], float, float]:
        """The count, mean, variance and squared distance to the mean after the model fits ``X``."""
        k = self._py_count + 1
        mean = self._py_mean + (X - self._py_mean) / k
        sq_dist = float(((X - mean) ** 2).sum())
        variance = (k - 1) / k * self._py_variance + sq_dist / (k - 1) if k > 1 else 0.0

        return k, mean, variance, sq_dist

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> TEDA:
        """Updates the count, the mean and the variance with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.
        """
        if self._rust_engine is not None:
            if isinstance(X, np.ndarray) and X.size == 1 and X.dtype.kind in "fiu":
                self._rust_engine.fit_scalar(float(X.item()))
            else:
                self._rust_engine.fit_partial(np.asarray(X, dtype=np.float64).ravel())
            if not _kernels.is_verify_mode():
                return self

        self._py_count, self._py_mean, self._py_variance, _ = self._updated(X)

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the instance with the statistics that include it, without changing the model.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The squared distance of the instance to the mean, divided by the variance.
            A score above :math:`m^2` means that the paper flags the instance with the threshold
            :math:`m`. Higher scores represent more anomalous instances.
        """
        if self._rust_engine is not None:
            if isinstance(X, np.ndarray) and X.size == 1 and X.dtype.kind in "fiu":
                s_rs = float(self._rust_engine.score_scalar(float(X.item())))
            else:
                s_rs = float(self._rust_engine.score_partial(np.asarray(X, dtype=np.float64).ravel()))
            if not _kernels.is_verify_mode():
                return s_rs
        else:
            s_rs = None

        _, _, variance, sq_dist = self._updated(X)
        s_py = sq_dist / variance if variance > 0.0 else 0.0
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"TEDA verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def _decide_from_score(self, score: float) -> int:
        return 1 if score > 9.0 else 0

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            if isinstance(X, np.ndarray) and X.size == 1 and X.dtype.kind in "fiu":
                return float(self._rust_engine.fit_score_scalar(float(X.item())))
            return float(self._rust_engine.fit_score_partial(np.asarray(X, dtype=np.float64).ravel()))
        return super().fit_score_partial(X, y)

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            if y is not None and len(X) != len(y):
                raise ValueError("X and y must have the same length.")
            if X.dtype == np.float32:
                out = np.asarray(self._rust_engine.fit_score_batch_f32(X), dtype=np.float64)
            else:
                out = np.asarray(
                    self._rust_engine.fit_score_batch(np.asarray(X, dtype=np.float64)),
                    dtype=np.float64,
                )
            self._sync_from_rust()
            return out
        return super().fit_score(X, y)
