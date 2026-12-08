from __future__ import annotations

from abc import abstractmethod
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from pysad.core.base_transformer import BaseTransformer


class BaseSKLearnProjector(BaseTransformer):
    """Abstract base projector class to wrap the random sklearn projectors.

    Args:
        num_components (int or 'auto'): The number of dimensions that the target will be projected into.
    """

    num_components: int | Literal["auto"]

    def __init__(self, num_components: int | Literal["auto"]) -> None:
        super().__init__(cast(int, num_components))
        self._components: Any | None = None

    @abstractmethod
    def _projector(self) -> GaussianRandomProjection | SparseRandomProjection:
        """Helper method to wrap sklearn projectors."""
        pass

    def _fit_projector(self, X: NDArray[Any]) -> None:
        """Draws the random projection matrix once, sized from the given instances.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): Input feature vectors.
        """
        if self.num_components == "auto" and X.shape[0] == 1:
            raise ValueError(
                "num_components='auto' is sized from the number of instances, so it cannot be resolved "
                "from a single instance. Call fit(X) on a batch first or set num_components to an int."
            )

        self._components = self._projector().fit(X).components_
        self.output_dims = self._components.shape[0]

    def fit(self, X: NDArray[Any]) -> BaseSKLearnProjector:
        """Draws the random projection matrix from all instances, which also resolves num_components='auto'.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): Input feature vectors.

        Returns:
            object: self.
        """
        if self._components is None:
            self._fit_projector(X)

        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Projects all instances, fitting the projector to them first if it is not fitted yet.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): Input feature vectors.

        Returns:
            np.float64 array of shape (num_instances, num_components): Projected feature vectors.
        """
        self.fit(X)
        if isinstance(X, np.ndarray) and X.ndim == 2:
            if len(X) == 0:
                return np.empty((0, self.output_dims), dtype=np.float64)
            if self._components is None:
                raise RuntimeError("Projection matrix is not fitted.")
            if issparse(self._components):
                return np.asarray(self._components.dot(X.T).T, dtype=np.float64)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                return np.asarray(X @ self._components.T, dtype=np.float64)

        return super().transform(X)

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Fits the projector to all instances, then projects them.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): Input feature vectors.

        Returns:
            np.float64 array of shape (num_instances, num_components): Projected feature vectors.
        """
        return self.fit(X).transform(X)

    def fit_partial(self, X: NDArray[Any]) -> BaseSKLearnProjector:
        """Fits particular (next) timestep's features to train the projector.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            object: self.
        """
        if self._components is None:
            self._fit_projector(X.reshape(1, -1))

        return self

    def transform_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Projects particular (next) timestep's vector to (possibly) lower dimensional space.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            np.float64 array of shape (num_components,): Projected feature vector.
        """
        if self._components is None:
            self._fit_projector(X.reshape(1, -1))

        # .dot rather than sklearn's transform: its matmul raises spurious FPE warnings with macOS Accelerate BLAS.
        # Sparse components stay sparse and use scipy's sparse product.
        if self._components is None:
            raise RuntimeError("Projection matrix is not fitted.")
        projected: NDArray[Any] = self._components.dot(X)
        return projected


class GaussianRandomProjector(BaseSKLearnProjector):
    """Reduces dimensionality through Gaussian random projection.

    The components of the random matrix are drawn from N(0, 1 / num_components). This text is taken from the `Sklearn documentation <https://scikit-learn.org/stable/modules/generated/sklearn.random_projection.GaussianRandomProjection.html#sklearn.random_projection.GaussianRandomProjection>`_.

    Args:
        num_components (int or 'auto'): Dimensionality of the target projection space. If ``'auto'``, the projector sets it from the number of instances and the bound of the Johnson-Lindenstrauss lemma, and ``eps`` controls the quality of the embedding. The Johnson-Lindenstrauss lemma can give very conservative estimates of the required number of components, because it makes no assumption on the structure of the dataset. ``'auto'`` needs the number of instances, so fit the projector on a batch with ``fit`` or ``fit_transform`` first (Default='auto').
        eps (float): Strictly positive value that controls the quality of the embedding by the Johnson-Lindenstrauss lemma when ``num_components`` is ``'auto'``. Smaller values give a better embedding and more dimensions in the target projection space (Default=0.1).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the random matrix. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.projection import GaussianRandomProjector
        >>> X = np.array([[0.0, 1.0, 2.0, 3.0],
        ...               [1.0, 2.0, 3.0, 4.0],
        ...               [2.0, 3.0, 4.0, 5.0],
        ...               [3.0, 4.0, 5.0, 6.0]])
        >>> projector = GaussianRandomProjector(num_components=2, random_state=0)
        >>> projector.fit_transform(X).shape
        (4, 2)
        >>> projector.fit_transform_partial(np.array([1.0, 2.0, 3.0, 4.0])).shape
        (2,)

    """

    def __init__(
        self,
        num_components: int | Literal["auto"] = "auto",
        *,
        eps: float = 0.1,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(num_components)
        self.eps = eps
        self.num_components = num_components
        self.random_state = random_state

    def _projector(self) -> GaussianRandomProjection:
        return GaussianRandomProjection(
            n_components=self.num_components, eps=self.eps, random_state=self.random_state
        )


class SparseRandomProjector(BaseSKLearnProjector):
    """Reduces dimensionality through sparse random projection with Sklearn's ``SparseRandomProjection``.

    The random matrix is sparse, which is cheaper to store and to multiply than a dense Gaussian matrix while keeping similar embedding quality. This text is adapted from the `Sklearn documentation <https://scikit-learn.org/stable/modules/generated/sklearn.random_projection.SparseRandomProjection.html#sklearn.random_projection.SparseRandomProjection>`_.

    Args:
        num_components (int or 'auto'): Dimensionality of the target projection space. If ``'auto'``, the projector sets it from the number of instances and the bound of the Johnson-Lindenstrauss lemma, and ``eps`` controls the quality of the embedding. The Johnson-Lindenstrauss lemma can give very conservative estimates of the required number of components, because it makes no assumption on the structure of the dataset. ``'auto'`` needs the number of instances, so fit the projector on a batch with ``fit`` or ``fit_transform`` first (Default='auto').
        density (float in range (0, 1] or 'auto'): Ratio of non-zero components in the random projection matrix. If ``'auto'``, the projector uses the minimum density that Ping Li et al. recommend, ``1 / sqrt(num_features)``. Use ``1 / 3`` for the original construction of Achlioptas, or ``1.0`` for a dense matrix (Default='auto').
        eps (float): Strictly positive value that controls the quality of the embedding by the Johnson-Lindenstrauss lemma when ``num_components`` is ``'auto'``. Smaller values give a better embedding and more dimensions in the target projection space (Default=0.1).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the random matrix. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.projection import SparseRandomProjector
        >>> X = np.array([[0.0, 1.0, 2.0, 3.0],
        ...               [1.0, 2.0, 3.0, 4.0],
        ...               [2.0, 3.0, 4.0, 5.0],
        ...               [3.0, 4.0, 5.0, 6.0]])
        >>> projector = SparseRandomProjector(num_components=2, random_state=0)
        >>> projector.fit_transform(X).shape
        (4, 2)
        >>> projector.fit_transform_partial(np.array([1.0, 2.0, 3.0, 4.0])).shape
        (2,)

    """

    def __init__(
        self,
        num_components: int | Literal["auto"] = "auto",
        density: float | Literal["auto"] = "auto",
        eps: float = 0.1,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(num_components)
        self.eps = eps
        self.density = density
        self.num_components = num_components
        self.random_state = random_state

    def _projector(self) -> SparseRandomProjection:
        return SparseRandomProjection(
            n_components=self.num_components,
            density=self.density,
            eps=self.eps,
            dense_output=True,
            random_state=self.random_state,
        )
