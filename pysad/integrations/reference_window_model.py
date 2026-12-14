from __future__ import annotations

from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from pysad.utils import _iterate

from ._batch_model import _BatchModel


class ReferenceWindowModel(_BatchModel):
    """Runs a batch model on a stream by retraining it on a reference window at regular intervals :cite:`xstream`.

    This wrapper keeps track of the reference window of size ``window_size``. For every ``sliding_size`` instances, it resets the model by training a new ``model_cls`` instance (such as a PyOD detector or scikit-learn outlier estimator) on the reference window. For scikit-learn :class:`~sklearn.base.OutlierMixin` estimators, ``decision_function`` is negated so higher scores mean more anomalous. This implementation is based on the reference windowing described in :cite:`xstream`.

    Without ``initial_window_X``, there is no reference window at the start. Until the first window is full, the model trains on all the instances so far when their number is a power of two (1, 2, 4, 8 and so on).

    Args:
        model_cls (class): The model class to be instantiated.
        window_size (int): The size of each window.
        sliding_size (int): The sliding length of the windows.
        initial_window_X (np.float64 array of shape (num_initial_instances, num_features)): Initial instances to fit (Default=None).
        initial_window_y (np.int32 array of shape (num_initial_instances,)): Initial window's ground truth labels. Used if not None. Needs to be ``None`` for the unsupervised ``model_cls`` models (Default=None).
        **kwargs (Keyword arguments): Keyword arguments that are passed to the ``model_cls``.

    Examples:
        >>> import numpy as np
        >>> from sklearn.ensemble import IsolationForest
        >>> from pysad.integrations import ReferenceWindowModel
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(10, 2))
        >>> model = ReferenceWindowModel(
        ...     model_cls=IsolationForest,
        ...     window_size=4,
        ...     sliding_size=2,
        ...     random_state=0,
        ... )
        >>> scores = [model.fit_score_partial(x) for x in X]
        >>> len(scores)
        10
    """

    def __init__(
        self,
        model_cls: type[Any],
        window_size: int,
        sliding_size: int,
        initial_window_X: NDArray[Any] | None = None,
        initial_window_y: NDArray[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        super().__init__(model_cls, **kwargs)

        self.window_size = window_size
        self.sliding_size = sliding_size

        self.cur_window_X: list[NDArray[Any]] = []
        self.cur_window_y: list[int] = []

        # A list of instances until the first window is full, an array after that.
        self.reference_window_X: NDArray[Any] | list[NDArray[Any]] | None = (
            None if initial_window_X is None else np.array(initial_window_X)
        )
        self.reference_window_y: NDArray[Any] | list[int] | None = (
            None if initial_window_y is None else np.array(initial_window_y)
        )

        if self.reference_window_X is not None:
            self._fit_model()
            self.initial_ref_window = True
        else:
            self.initial_ref_window = False

    def _should_refit(self, next_len: int) -> bool:
        """Check if the model should be refitted after adding the next instance.

        Args:
            next_len: The length of cur_window_X after adding the next instance.

        Returns:
            bool: True if a refit should occur.
        """
        if (
            not self.initial_ref_window
            and next_len < self.window_size
            and (self.reference_window_X is None or len(self.reference_window_X) < self.window_size)
        ):
            # Until the first window is full, refit when the number of instances is a power of two.
            return (next_len & (next_len - 1)) == 0
        # After the first window is full, refit every sliding_size instances.
        return next_len % self.sliding_size == 0

    def _update_reference_window(self, y: int | None = None) -> None:
        """Update the reference window with the current window and refit the model."""
        self.reference_window_X = np.concatenate(
            [self.reference_window_X, self.cur_window_X], axis=0
        )
        self.reference_window_X = self.reference_window_X[
            max(0, len(self.reference_window_X) - self.window_size) :
        ]

        if y is not None:
            self.reference_window_y = np.concatenate(
                [self.reference_window_y, self.cur_window_y], axis=0
            )
            self.reference_window_y = self.reference_window_y[
                max(0, len(self.reference_window_y) - self.window_size) :
            ]

        self.cur_window_X = []
        self.cur_window_y = []
        self._fit_model()

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> Self:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): The label of the instance (Optional for unsupervised models, default=None).

        Returns:
            object: self.
        """
        self.cur_window_X.append(np.array(X))

        if y is not None:
            self.cur_window_y.append(y)

        next_len = len(self.cur_window_X)
        if self._should_refit(next_len):
            if not self.initial_ref_window and next_len < self.window_size:
                # First window filling: copy current window as reference window
                self.reference_window_X = self.cur_window_X.copy()
                self.reference_window_y = self.cur_window_y.copy() if y is not None else None
                self._fit_model()
            else:
                # Sliding window update
                self._update_reference_window(y)

        return self

    def _fit_model(self) -> None:
        self.reset_model()

        if self.reference_window_y is None:
            self.model.fit(self.reference_window_X)
        else:
            self.model.fit(self.reference_window_X, self.reference_window_y)

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self.model is None:  # there is no model before the first fit
            return 0.0

        return self._score_one(X)

    def score(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scores all instances in order.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to score, in order.

        Returns:
            np.float64 array of shape (num_instances,): The anomalousness scores of the instances in order.
        """
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)

        if self.model is None:
            return np.zeros(len(X), dtype=np.float64)

        return self._score_batch(X)

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Applies ``fit_score_partial`` to each instance in order and returns the scores.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit, in order.
            y (np.int32 array of shape (num_instances,)): The labels of the instances, in order (Default=None).

        Returns:
            np.float64 array of shape (num_instances,): The anomalousness scores of the instances in order.
        """
        y_pred = np.empty(len(X), dtype=np.float64)
        start = 0
        for i, (xi, yi) in enumerate(_iterate(X, y)):
            next_len = len(self.cur_window_X) + 1
            refit = self._should_refit(next_len)

            if refit:
                y_pred[start : i + 1] = self.score(X[start : i + 1])
                start = i + 1

            self.fit_partial(xi, yi)

        if start < len(X):
            y_pred[start:] = self.score(X[start:])

        return y_pred
