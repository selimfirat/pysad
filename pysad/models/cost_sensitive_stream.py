from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float


class CostSensitiveStreamModel(BaseModel):
    """Scores each instance with the decision margin of a cost-sensitive online classifier :cite:`wang2013cost`.

    The model implements the Cost-Sensitive Online Gradient Descent II algorithm from the paper. The paper treats the positive class as rare. Its analysis assumes that each instance has norm at most one. It uses the weighted hinge loss

    ``loss = cost_ratio * max(0, 1 - y * dot(w, x))`` for a positive instance, and ``loss = max(0, 1 - y * dot(w, x))`` for a negative instance.

    The online gradient descent update changes the weight vector only when the signed margin is below one. For an active update, the update is ``w += learning_rate * cost_weight * y * x``. Here, ``y`` is one for the positive class and minus one for the negative class. The score is ``dot(w, x)``. Higher scores mean that the model considers an instance more anomalous.

    The model maps label one to the paper's positive class and label zero to its negative class. A missing label means that the instance is normal. This lets the model learn from a stream without anomaly feedback. It also means that an unlabeled anomaly can affect the decision boundary.

    The paper returns a hard class label. This class returns the signed margin so that callers can rank instances. The paper tunes the learning rate and cost ratio for each dataset. This class exposes both values. The default cost ratio is 1,000 because missing an anomaly costs much more than a false alarm.

    Reference implementation:
        Searches of Papers with Code, GitHub, CRAN, and PyPI found no authors' implementation or compatible public implementation. This implementation follows the paper. This implementation copies no reference code.

    The model keeps one weight vector. Its memory and update time do not grow with the stream length.

    Args:
        cost_ratio (float): The cost of a missed anomaly divided by the cost of a false alarm. This is the weight ``rho`` for the positive class in the paper. It must be positive (Default=1000.0).
        learning_rate (float): The online gradient descent step size, ``eta`` in the paper. It must be positive (Default=0.01).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import CostSensitiveStreamModel
        >>> model = CostSensitiveStreamModel(cost_ratio=10.0, learning_rate=0.1)
        >>> for _ in range(5):
        ...     _ = model.fit_partial(np.array([-1.0, 0.0]), y=0)
        ...     _ = model.fit_partial(np.array([1.0, 0.0]), y=1)
        >>> model.score_partial(np.array([1.0, 0.0])) > model.score_partial(np.array([-1.0, 0.0]))
        True
    """

    def __init__(self, cost_ratio: float = 1000.0, learning_rate: float = 0.01) -> None:
        self.cost_ratio = _finite_float(cost_ratio, "cost_ratio")
        self.learning_rate = _finite_float(learning_rate, "learning_rate")
        if self.cost_ratio <= 0.0:
            raise ValueError(f"cost_ratio must be positive, got {self.cost_ratio}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")

        self._py_weights: NDArray[np.float64] | None = None
        self._rust_engine = (
            _kernels.CostSensitiveStreamEngine(
                cost_ratio=float(self.cost_ratio),
                learning_rate=float(self.learning_rate),
            )
            if _kernels.should_use_rust(None, _kernels.CostSensitiveStreamEngine)
            else None
        )

    @property
    def weights_(self) -> NDArray[np.float64] | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            w = self._rust_engine.weights()
            return None if w is None else np.asarray(w, dtype=np.float64)
        return self._py_weights

    @weights_.setter
    def weights_(self, value: NDArray[np.float64] | None) -> None:
        self._py_weights = value

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> CostSensitiveStreamModel:
        """Updates the model with the next instance and its label.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int or None): The label of the instance. One marks an anomaly, and zero marks a normal instance. None treats the instance as normal (Default=None).

        Raises:
            ValueError: If `y` is not 0, 1, or None.

        Returns:
            object: The model itself.
        """
        if y is None:
            y_arg: int | None = None
        elif not isinstance(y, bool) and y == 0:
            y_arg = 0
        elif not isinstance(y, bool) and y == 1:
            y_arg = 1
        elif isinstance(y, bool):
            # In Python bool is a subclass of int, matching y == 0 / y == 1 semantics.
            y_arg = int(y)
        else:
            raise ValueError(f"y must be 0, 1, or None, got {y!r}.")

        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr, y_arg)
            if not _kernels._verify_active:
                return self
        return self._fit_partial_py(X, y)

    def _fit_partial_py(self, X: NDArray[Any], y: int | None = None) -> CostSensitiveStreamModel:
        if y is None or y == 0:
            signed_label = -1.0
            cost_weight = 1.0
        elif y == 1:
            signed_label = 1.0
            cost_weight = self.cost_ratio
        else:
            raise ValueError(f"y must be 0, 1, or None, got {y!r}.")

        x = np.asarray(X, dtype=np.float64)
        if self._py_weights is None:
            self._py_weights = np.zeros(x.shape[0], dtype=np.float64)

        margin = signed_label * float(self._py_weights @ x)
        if margin < 1.0:
            self._py_weights += self.learning_rate * cost_weight * signed_label * x

        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the next instance without changing the model.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The signed decision margin. Higher scores mean that the model considers the instance more anomalous.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_partial_py(arr)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"CostSensitiveStreamModel verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[Any]) -> float:
        if self._py_weights is None:
            return 0.0

        x = np.asarray(X, dtype=np.float64)
        return float(self._py_weights @ x)

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        """Scores and fits one instance in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            if y is None:
                y_arg: int | None = None
            elif y == 0:
                y_arg = 0
            elif y == 1:
                y_arg = 1
            else:
                raise ValueError(f"y must be 0, 1, or None, got {y!r}.")
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X), y_arg))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> CostSensitiveStreamModel:
        """Fits a batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if y is None:
                self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
                return self
            y_arr = np.asarray(y)
            if (
                y_arr.ndim == 1
                and y_arr.dtype.kind in "iub"
                and np.all((y_arr == 0) | (y_arr == 1))
            ):
                self._rust_engine.fit_batch_labeled(
                    np.asarray(arr, dtype=np.float64),
                    np.asarray(y_arr, dtype=np.int64),
                )
                return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X)) is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if y is None:
                if arr.dtype == np.float32:
                    return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
                return np.asarray(
                    self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                    dtype=np.float64,
                )
            y_arr = np.asarray(y)
            if (
                y_arr.ndim == 1
                and y_arr.dtype.kind in "iub"
                and np.all((y_arr == 0) | (y_arr == 1))
            ):
                return np.asarray(
                    self._rust_engine.fit_score_batch_labeled(
                        np.asarray(arr, dtype=np.float64),
                        np.asarray(y_arr, dtype=np.int64),
                    ),
                    dtype=np.float64,
                )
        return super().fit_score(X, y)
