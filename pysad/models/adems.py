from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import norm

from pysad import _kernels
from pysad.core.base_model import BaseModel

__bibtex__ = r"""
@article{huang2015streaming,
  title={Streaming anomaly detection using randomized matrix sketching},
  author={Huang, Hao and Kasiviswanathan, Shiva Prasad},
  journal={Proceedings of the VLDB Endowment},
  volume={9},
  number={3},
  pages={192--203},
  year={2015},
  doi={10.14778/2850583.2850593}
}
"""


class ADeMS(BaseModel):
    """Scores each instance by how badly a Frequent Directions sketch of the earlier normal instances reconstructs it :cite:`huang2015streaming`.

    This is AnomDetect (Algorithm 1) with DetUpdate (Algorithm 3), called ADeMS in the paper. Each instance is one column, so each call to ``fit_partial`` is a timestep with batch size one. The model scales each instance to unit L2 norm before scoring and fitting. The score is the Euclidean reconstruction error ``||X - U U^T X||`` on the normalized input, using the basis from earlier accepted instances. ``score_partial`` never learns; ``fit_score_partial`` scores before learning.

    DetUpdate computes the SVD of ``[B, X]``, keeps ``sketch_size`` left singular vectors and shrinks their squared singular values by the smallest retained squared singular value. The scoring basis consists of the first ``num_components`` vectors BEFORE shrinkage, as specified in Algorithm 3. Memory is O(num_features * sketch_size); update time is O(num_features * sketch_size ** 2), independent of stream length.

    ``initial_X`` bootstraps the model from trusted normal instances (Section 4.1), in one DetUpdate call without threshold filtering. Later instances are accepted only when their score is at most ``threshold``. With no threshold, all instances are accepted. This corresponds to an infinite threshold in Algorithm 1. Without ``initial_X``, the sketch starts empty, and the initial score is 1 for non-zero instances. A finite threshold requires ``initial_X`` so it does not reject every new direction during initialization.

    Conventions where the paper leaves behavior unspecified: until the data has rank ``num_components``, only singular vectors with numerically nonzero singular values are used. Zero instances score zero and leave the sketch unchanged. Empty or all-zero training data gives an empty basis. The default sketch size is ceil(sqrt(num_features)), capped at num_features; the default component count is max(1, num_features // 5), capped at the sketch size. These combine the paper's suggested sketch size and experimental component count. Algorithm 3 permits equality of these counts, although its relative-error bound requires strictly fewer components than sketch columns. This deterministic variant has no random state.

    Compared with the MIT-licensed ``takuti/stream-anomaly-detect`` reference (``SketchUpdate``), this class follows the paper's normalization of every column. Scores agree on matching parameters. This class returns scores without learning, uses one instance per timestep, and omits the reference's optional batch percentile filtering. Rank-deficient initialization uses the numerical-rank convention above instead of arbitrary null-space directions.

    Args:
        num_components (int or None): The number of singular vectors that reconstruct an instance, k in the paper. None uses num_features // 5, at least 1 and at most ``sketch_size`` (Default=None).
        sketch_size (int or None): The number of columns of the sketch, l in the paper. None uses ceil(sqrt(num_features)) (Default=None).
        threshold (float or None): The score above which ``fit_partial`` does not fit an instance, zeta in the paper. None fits every instance (Default=None).
        initial_X (np.float64 array of shape (num_instances, num_features) or None): Normal instances that build the first sketch without the threshold (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import ADeMS
        >>> base = np.tile([1.0, 0.0, 0.0, 0.0], (16, 1))
        >>> model = ADeMS(num_components=1, sketch_size=2, initial_X=base)
        >>> model.score_partial(np.array([0.0, 0.0, 0.0, 1.0])) > model.score_partial(base[0])
        True
    """

    def __init__(
        self,
        num_components: int | None = None,
        sketch_size: int | None = None,
        threshold: float | None = None,
        initial_X: NDArray[np.float64] | None = None,
    ) -> None:
        if threshold is not None and initial_X is None:
            raise ValueError(
                "threshold needs initial_X, because an empty basis scores each non-zero instance as 1."
            )
        self.num_components = num_components
        self.sketch_size = sketch_size
        self.threshold = threshold
        self._py_to_init = True
        self._py_sketch_size = 0
        self._py_num_components = 0
        self._py_sketch: NDArray[np.float64] = np.zeros((0, 0))
        self._py_components: NDArray[np.float64] = np.zeros((0, 0))
        self._rust_engine = (
            _kernels.AdemsEngine(
                num_components=None if num_components is None else int(num_components),
                sketch_size=None if sketch_size is None else int(sketch_size),
                threshold=None if threshold is None else float(threshold),
            )
            if _kernels.should_use_rust(None, _kernels.AdemsEngine)
            else None
        )
        if initial_X is not None:
            initial_arr = np.asarray(initial_X, dtype=np.float64)
            if self._rust_engine is not None:
                self._rust_engine.fit_initial_batch(np.ascontiguousarray(initial_arr))
            if self._rust_engine is None or _kernels._verify_active:
                self._init_model(initial_arr.shape[1])
                if initial_arr.shape[0] and np.any(initial_arr):
                    self._update(self._normalize_batch(initial_arr.T))

    @property
    def to_init(self) -> bool:
        if self._rust_engine is not None and not _kernels._verify_active:
            return bool(self._rust_engine.to_init)
        return self._py_to_init

    @to_init.setter
    def to_init(self, value: bool) -> None:
        self._py_to_init = bool(value)

    @property
    def sketch_size_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.sketch_size_resolved)
        return self._py_sketch_size

    @sketch_size_.setter
    def sketch_size_(self, value: int) -> None:
        self._py_sketch_size = int(value)

    @property
    def num_components_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.num_components_resolved)
        return self._py_num_components

    @num_components_.setter
    def num_components_(self, value: int) -> None:
        self._py_num_components = int(value)

    @property
    def sketch_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            d = int(self._rust_engine.dim)
            cols = int(self._rust_engine.sketch_cols)
            arr: NDArray[np.float64] = np.asarray(
                self._rust_engine.sketch(), dtype=np.float64
            ).reshape(d, cols)
            return arr
        return self._py_sketch

    @sketch_.setter
    def sketch_(self, value: NDArray[np.float64]) -> None:
        self._py_sketch = value

    @property
    def components_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            d = int(self._rust_engine.dim)
            cols = int(self._rust_engine.comp_cols)
            arr: NDArray[np.float64] = np.asarray(
                self._rust_engine.components(), dtype=np.float64
            ).reshape(d, cols)
            return arr
        return self._py_components

    @components_.setter
    def components_(self, value: NDArray[np.float64]) -> None:
        self._py_components = value

    def _init_model(self, num_features: int) -> None:
        sketch_size = self.sketch_size or int(np.ceil(np.sqrt(num_features)))
        self._py_sketch_size = min(sketch_size, num_features)
        if self.num_components is not None and self.num_components > self._py_sketch_size:
            raise ValueError(
                f"num_components must be at most the sketch size {self._py_sketch_size}, got {self.num_components}."
            )
        default_components = min(max(1, num_features // 5), self._py_sketch_size)
        self._py_num_components = self.num_components or default_components
        self._py_sketch = np.zeros((num_features, 0))
        self._py_components = np.zeros((num_features, 0))
        self._py_to_init = False

    @staticmethod
    def _normalize(x: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """Normalize a single instance to unit L2 norm, with overflow/underflow protection."""
        scale = np.abs(x).max()
        if scale == 0.0:
            return None
        y = x / scale
        nrm = np.linalg.norm(y)
        if nrm == 0.0:
            return None
        unit: NDArray[np.float64] = y / nrm
        return unit

    def _normalize_batch(self, Y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Normalize each column of Y to unit L2 norm, dropping zero columns."""
        normalized = []
        for i in range(Y.shape[1]):
            col = self._normalize(Y[:, i])
            if col is not None:
                normalized.append(col)
        if not normalized:
            return np.zeros((Y.shape[0], 0))
        return np.column_stack(normalized)

    @staticmethod
    def _instance(X: NDArray[np.float64]) -> NDArray[np.float64]:
        # A fresh contiguous copy, so that every BLAS call sees the same memory layout and
        # alignment whatever array the caller passes, including a reused buffer.
        return np.array(X, dtype=np.float64, order="C", copy=True)

    def _update(self, Y: NDArray[np.float64]) -> None:
        # DetUpdate (Algorithm 3) with the new instances in the columns of Y, shape (num_features, n).
        D = np.hstack([self._py_sketch, Y])  # (num_features, num_columns + n)
        U, s, _ = np.linalg.svd(D, full_matrices=False)
        ell = self._py_sketch_size
        # Factoring out s avoids overflow/underflow from squaring singular values.
        retained = s[:ell]
        ratio = np.zeros_like(retained)
        if s.size >= ell:
            np.divide(s[ell - 1], retained, out=ratio, where=retained != 0)
        shrunk = retained * np.sqrt(np.maximum((1.0 - ratio) * (1.0 + ratio), 0.0))
        self._py_sketch = U[:, :ell] * shrunk
        # The singular vectors with nonzero singular values, as np.linalg.matrix_rank decides.
        k = min(
            self._py_num_components,
            int((s > s[0] * (max(D.shape) * np.finfo(s.dtype).eps)).sum()),
        )
        # A copy, since pickle stores a view as a contiguous array, which changes the rounding of _residual.
        self._py_components = U[:, :k].copy()

    def _residual(self, y: NDArray[np.float64]) -> float:
        U = self._py_components
        return float(norm(y - U @ (U.T @ y)))

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> ADeMS:
        """Updates the sketch with the next instance, unless its score is above ``threshold``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if not _kernels._verify_active:
                return self
        return self._fit_partial_py(X)

    def _fit_partial_py(self, X: NDArray[np.float64]) -> ADeMS:
        if self._py_to_init:
            self._init_model(X.shape[0])
        x = self._instance(X)
        x_norm = self._normalize(x)
        if x_norm is None or (
            self.threshold is not None and self._residual(x_norm) > self.threshold
        ):
            return self
        self._update(x_norm[:, None])

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the instance by the norm of its residual after the projection on the top singular vectors.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The score of the instance, between 0 and 1. Higher scores represent more anomalous instances.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_partial_py(arr)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"ADeMS verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[np.float64]) -> float:
        if self._py_to_init:
            # Before any fit, the basis is empty, so the residual is the norm of the normalized instance.
            x = self._instance(X)
            x_norm = self._normalize(x)
            return 0.0 if x_norm is None else 1.0
        x = self._instance(X)
        x_norm = self._normalize(x)
        return 0.0 if x_norm is None else self._residual(x_norm)

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one instance in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> ADeMS:
        """Fits a batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, require_finite=True))
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, require_finite=True))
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
        """Scores and fits a batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, require_finite=True))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
