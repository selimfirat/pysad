from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _int_at_least


class IDKS(BaseModel):
    r"""Scores each instance by its similarity to the data distribution of a sliding window (IDK-S) :cite:`xu2026idks`.

    IDK-S is the streaming form of the Isolation Distributional Kernel (IDK). It represents a window
    of recent instances as a set of hypersphere partitions. Each partition picks ``num_samples``
    random samples from the window, and each sample is the center of a hypersphere whose radius is its
    distance to the nearest other sample of the same partition. An instance falls into the hypersphere
    of the closest sample when it is closer than that sample's radius. The feature map of an instance
    marks, for each partition, the sample it falls into. The normal score of an instance is the
    average, over the partitions, of the fraction of the window that falls into the same sample as the
    instance. The anomaly score is the negated normal score, so higher scores mean more anomalous
    instances.

    The paper shows that replacing the samples tied to obsolete instances with new samples from the new
    instance is statistically equivalent to retraining IDK on the current window. This model keeps only
    one fixed window and the partitions of that window, so one call stays bounded as the stream grows.

    Deviations from the paper:

    - The paper scores a new instance with the updated window that already contains it. This model
      scores the instance before it is added to the window (prequential evaluation), so the instance's
      own state never contributes to its score.
    - The paper slides the window by an update step size larger than one. This model slides by one
      instance per call, which matches the one-instance PySAD interface.
    - Equation 5 marks every sample at the minimum distance. This model marks one sample when
      several samples share the minimum distance.
    - Equation 5 accepts a sample only when the distance is less than its radius. This model keeps
      that strict comparison. The reference code accepts a distance equal to the radius.

    Args:
        input_shape (int): Number of features. Must be an int >= 1 (a NumPy integer is accepted, but
            not a bool): `TypeError` is raised for other types and `ValueError` for values below 1.
            Every instance must be an array of shape (input_shape,) or (1, input_shape), or
            `ValueError` is raised before the model changes.
        window_size (int): Number of recent instances in the sliding window, the paper's :math:`\omega`.
            Must be an int > num_samples (a NumPy integer is accepted, but not a bool).
            The default of 100 is a choice of this implementation. The paper uses
            :math:`\omega = 2048` (Default=100).
        num_partitions (int): Number of partitions, the paper's :math:`t`. Must be an int >= 1
            (a NumPy integer is accepted, but not a bool).
            The default of 50 is a choice of this implementation. The paper uses :math:`t = 100`
            and calls it the default (Default=50).
        num_samples (int): Number of samples per partition, the paper's :math:`\psi`. Must be an int
            between 2 and window_size - 1 (a NumPy integer is accepted, but not a bool)
            (Default=4).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the
            samples. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds
            (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import IDKS
        >>> rng = np.random.default_rng(0)
        >>> model = IDKS(input_shape=3, window_size=30, num_partitions=10, num_samples=4, random_state=0)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(35, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        input_shape: int,
        window_size: int = 100,
        num_partitions: int = 50,
        num_samples: int = 4,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        input_shape = _int_at_least(input_shape, "input_shape", 1)
        self.window_size = _int_at_least(window_size, "window_size", 1)
        self.num_partitions = _int_at_least(num_partitions, "num_partitions", 1)
        self.num_samples = _int_at_least(num_samples, "num_samples", 2)
        if self.window_size <= self.num_samples:
            raise ValueError(
                "window_size must be greater than num_samples, "
                f"got window_size={self.window_size} and num_samples={self.num_samples}."
            )
        self._input_shape = input_shape
        self.rng = check_random_state(random_state)
        # The sliding window of the most recent instances, filled in order.
        self.window_ = np.empty((self.window_size, input_shape), dtype=np.float64)
        self._py_window_index = 0
        self._py_window_count = 0
        self._py_initialized = False
        # samples_[p, s] is the center of sample s of partition p. Filled by _initialize.
        self.samples_ = np.empty(
            (self.num_partitions, self.num_samples, input_shape), dtype=np.float64
        )
        # sample_window_index_[p, s] is the position in window_ that sample s of partition p was drawn from.
        self.sample_window_index_ = np.full((self.num_partitions, self.num_samples), -1, dtype=int)
        # radius_sq_[p, s] is the squared radius of sample s of partition p. Filled by _initialize.
        self.radius_sq_ = np.empty((self.num_partitions, self.num_samples), dtype=np.float64)
        # feature_maps_[i] is the feature map of window_[i]. Filled by _initialize.
        self.num_detectors = self.num_partitions * self.num_samples
        self.feature_maps_ = np.empty((self.window_size, self.num_detectors), dtype=np.float64)
        # sigma_phi_[j] is the sum of feature map entry j over the window. Filled by _initialize.
        self.sigma_phi_ = np.zeros(self.num_detectors, dtype=np.float64)
        self._rust_engine = (
            _kernels.IdksEngine(
                input_shape=int(input_shape),
                window_size=int(self.window_size),
                num_partitions=int(self.num_partitions),
                num_samples=int(self.num_samples),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.IdksEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    @property
    def initialized_(self) -> bool:
        if self._rust_engine is not None and not _kernels._verify_active:
            return bool(self._rust_engine.initialized)
        return self._py_initialized

    @initialized_.setter
    def initialized_(self, value: bool) -> None:
        self._py_initialized = bool(value)

    @property
    def window_count_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.window_count)
        return self._py_window_count

    @window_count_.setter
    def window_count_(self, value: int) -> None:
        self._py_window_count = int(value)

    @property
    def window_index_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.window_index)
        return self._py_window_index

    @window_index_.setter
    def window_index_(self, value: int) -> None:
        self._py_window_index = int(value)

    def _checked_1d(self, X: Any) -> NDArray[np.float64]:
        if (
            type(X) is np.ndarray
            and X.ndim == 1
            and len(X) == self._input_shape
            and X.dtype == np.float64
            and X.flags.c_contiguous
        ):
            return X
        return self._instance(X).ravel()

    def _instance(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """``X`` as a (1, num_features) row, or raises if it is not one instance of the fitted feature count."""
        num_features = self.window_.shape[1]
        X = np.asarray(X, dtype=np.float64)
        if X.shape not in ((num_features,), (1, num_features)):
            raise ValueError(
                f"IDKS expects one instance of shape ({num_features},) or (1, {num_features}), "
                f"got an array of shape {X.shape}."
            )

        return X.reshape(1, num_features)

    def _compute_radii(self, part: int) -> None:
        """The squared radius of every sample of partition ``p``: its distance to the nearest other sample."""
        samples = self.samples_[part]
        diff = samples[:, None, :] - samples[None, :, :]
        d2 = (diff**2).sum(axis=-1)
        np.fill_diagonal(d2, np.inf)
        self.radius_sq_[part] = d2.min(axis=1)

    def _single_feature_map(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """The feature map of one instance against the current partitions, as a flat (num_detectors,) array."""
        d2 = ((self.samples_ - x[None, None, :]) ** 2).sum(axis=-1)
        nearest = d2.argmin(axis=1)
        nearest_d2 = d2[np.arange(self.num_partitions), nearest]
        within = nearest_d2 < self.radius_sq_[np.arange(self.num_partitions), nearest]
        fmap = np.zeros((self.num_partitions, self.num_samples), dtype=np.float64)
        fmap[np.arange(self.num_partitions), nearest] = within

        return fmap.ravel()

    def _partition_feature_map(self, window: NDArray[np.float64], part: int) -> NDArray[np.float64]:
        """The feature map of every row of ``window`` against partition ``part``, as a (num_instances, num_samples) array."""
        d2 = ((window[:, None, :] - self.samples_[part][None, :, :]) ** 2).sum(axis=-1)
        nearest = d2.argmin(axis=1)
        nearest_d2 = d2[np.arange(window.shape[0]), nearest]
        within = nearest_d2 < self.radius_sq_[part, nearest]
        fmap = np.zeros((window.shape[0], self.num_samples), dtype=np.float64)
        fmap[np.arange(window.shape[0]), nearest] = within

        return fmap

    def _initialize(self) -> None:
        """Builds the partitions from the first full window and the feature maps of all its instances."""
        num_samples = self.num_samples
        num_partitions = self.num_partitions
        for part in range(num_partitions):
            choice = self.rng.choice(self.window_size, size=num_samples, replace=False)
            self.samples_[part] = self.window_[choice]
            self.sample_window_index_[part] = choice
            self._compute_radii(part)
        blocks = [self._partition_feature_map(self.window_, part) for part in range(num_partitions)]
        self.feature_maps_[:] = np.concatenate(blocks, axis=1)
        self.sigma_phi_[:] = self.feature_maps_.sum(axis=0)
        self._py_initialized = True
        self._py_window_index = 0

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> IDKS:
        """Updates the model with the next instance: buffers it until the first window is full, then slides the window by one.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.

        Raises:
            ValueError: If `X` is not of shape (input_shape,) or (1, input_shape). The model is left unchanged.
        """
        if self._rust_engine is not None:
            _kernels.sync_rust_rng(self, self._rust_engine)
            arr = self._checked_1d(X)
            self._rust_engine.fit_partial(arr)
            if _kernels._verify_active:
                self._fit_partial_py(arr, y)
            return self
        return self._fit_partial_py(X, y)

    def _fit_partial_py(self, X: NDArray[np.float64], y: int | None = None) -> IDKS:
        X = self._instance(X)
        x = X.reshape(-1)
        if not self._py_initialized:
            self.window_[self._py_window_index] = x
            self._py_window_index += 1
            self._py_window_count += 1
            if self._py_window_count == self.window_size:
                self._initialize()

            return self

        write_pos = self._py_window_index
        fmap_old = self.feature_maps_[write_pos].copy()
        x_fmap = self._single_feature_map(x)
        self.window_[write_pos] = x
        affected = [
            int(part)
            for part in np.flatnonzero(np.any(self.sample_window_index_ == write_pos, axis=1))
        ]
        affected_set = set(affected)
        for part in affected:
            sample_idxs = np.flatnonzero(self.sample_window_index_[part] == write_pos)
            for s in sample_idxs:
                self.samples_[part, s] = x
                self.sample_window_index_[part, s] = write_pos
            self._compute_radii(part)
            block = slice(part * self.num_samples, (part + 1) * self.num_samples)
            old_entries = self.feature_maps_[:, block].copy()
            new_entries = self._partition_feature_map(self.window_, part)
            self.sigma_phi_[block] += new_entries.sum(axis=0) - old_entries.sum(axis=0)
            self.feature_maps_[:, block] = new_entries
        for part in range(self.num_partitions):
            if part in affected_set:
                continue
            block = slice(part * self.num_samples, (part + 1) * self.num_samples)
            self.sigma_phi_[block] += x_fmap[block] - fmap_old[block]
            self.feature_maps_[write_pos, block] = x_fmap[block]
        self._py_window_index = (write_pos + 1) % self.window_size

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance against the current window, without changing the model.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent
                more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The negated normal score of the input instance, as a Python float. Before the first
            window is full, the model has no partition yet and the score is 0.0.

        Raises:
            ValueError: If `X` is not of shape (input_shape,) or (1, input_shape).
        """
        if self._rust_engine is not None:
            arr = self._checked_1d(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if _kernels._verify_active:
                s_py = self._score_partial_py(arr)
                assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                    f"IDKS verify: {s_rs} vs {s_py}"
                )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[np.float64]) -> float:
        X = self._instance(X)
        if not self._py_initialized:
            return 0.0

        x = X.reshape(-1)
        fmap = self._single_feature_map(x)
        normal_score = float((fmap * self.sigma_phi_).sum()) / (
            self.num_partitions * self.window_size
        )

        return -normal_score

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one instance in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            _kernels.sync_rust_rng(self, self._rust_engine)
            return float(self._rust_engine.fit_score_partial(self._checked_1d(X)))
        return super().fit_score_partial(X, y)

    def fit(self, X: Any, y: Any = None) -> IDKS:
        """Fits a batch of instances in order."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, expected_cols=self._input_shape
                )
            )
            is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, expected_cols=self._input_shape
                )
            )
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(arr, dtype=np.float64)), dtype=np.float64
            )
        return super().score(X)

    def fit_score(self, X: Any, y: Any = None) -> NDArray[np.float64]:
        """Scores and fits a batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, expected_cols=self._input_shape
                )
            )
            is not None
        ):
            _kernels.sync_rust_rng(self, self._rust_engine)
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
