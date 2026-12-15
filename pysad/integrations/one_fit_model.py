from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._batch_model import _BatchModel


class OneFitModel(_BatchModel):
    """Runs a batch model on a stream by fitting it once on initial instances.

    The wrapper fits ``model_cls`` (such as a PyOD detector or scikit-learn outlier estimator) to the initial instances. Then it scores all incoming instances with this fitted model and does not learn from them. For scikit-learn :class:`~sklearn.base.OutlierMixin` estimators, ``decision_function`` is negated so higher scores mean more anomalous.

    Args:
        model_cls (class): The model class to be instantiated.
        initial_X (np.float64 array of shape (num_initial_instances, num_features)): Initial instances to fit.
        initial_y (np.int32 array of shape (num_initial_instances,)): Initial window's ground truth labels. Used if not None. Needs to be ``None`` for the unsupervised ``model_cls`` models (Default=None).
        **kwargs (Keyword arguments): Keyword arguments that are passed to the ``model_cls``.

    Examples:
        >>> import numpy as np
        >>> from sklearn.ensemble import IsolationForest
        >>> from pysad.integrations import OneFitModel
        >>> rng = np.random.default_rng(0)
        >>> X_train = rng.normal(size=(20, 2))
        >>> model = OneFitModel(
        ...     model_cls=IsolationForest,
        ...     initial_X=X_train,
        ...     random_state=0,
        ... )
        >>> score = model.score_partial(np.array([0.0, 0.0]))
        >>> isinstance(score, float)
        True
    """

    def __init__(
        self,
        model_cls: type[Any],
        initial_X: NDArray[Any],
        initial_y: NDArray[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_cls, **kwargs)

        self.initial_y = initial_y
        self.initial_X = initial_X
        self._fit_model()

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> OneFitModel:
        """Does nothing, because the model is fitted only once on the initial instances.

        Args:
            X (np.float64 array of shape (num_features,)): Ignored.
            y (int or None): Ignored (Default=None).

        Returns:
            object: The model itself.
        """
        return self

    def _fit_model(self) -> None:
        self.reset_model()

        if self.initial_y is None:
            self.model.fit(self.initial_X)
        else:
            self.model.fit(self.initial_X, self.initial_y)

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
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

        return self._score_batch(X)

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Scores all instances in order without updating the model.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to score, in order.
            y (np.int32 array of shape (num_instances,)): Ignored (Default=None).

        Returns:
            np.float64 array of shape (num_instances,): The anomalousness scores of the instances in order.
        """
        return self.score(X)
