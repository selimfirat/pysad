from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import blas as _blas
from sklearn.kernel_approximation import RBFSampler
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float, _int_at_least

ddot, dsymv, dsyr, dsyrk = _blas.get_blas_funcs(("dot", "symv", "syr", "syrk"), dtype=np.float64)


def _unit_interval(value: float, name: str) -> float:
    """Returns `value` as a Python float, or raises if it is not a real number in [0, 1]."""
    value = _finite_float(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}.")

    return value


def _states(
    X: NDArray[np.float64], weights: NDArray[np.float64], offset: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The unit-norm random Fourier feature states of the rows of ``X``."""
    # Use np.dot rather than @ to avoid spurious Accelerate BLAS FPE warnings on macOS.
    vals: NDArray[np.float64] = np.cos(np.dot(np.atleast_2d(X), weights) + offset)
    vals /= np.linalg.norm(vals, axis=1, keepdims=True)
    return vals


def _adapt_features(
    X: NDArray[np.float64],
    weights: NDArray[np.float64],
    offset: NDArray[np.float64],
    gamma: float,
    learning_rate: float,
    rng: np.random.RandomState,
    num_steps: int = 50,
    batch_size: int = 1024,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Fits the random Fourier features to the Gaussian kernel on random pairs of rows of ``X``.

    Minimizes the mean squared error between :math:`\exp(-\gamma \|x - y\|^2)` and the inner product of the states of :math:`x` and :math:`y` with Adam, from ``learning_rate`` decaying linearly to 1e-7 over ``num_steps`` steps of ``batch_size`` pairs, as the authors' code does.

    Returns:
        tuple: The fitted weights and offset.
    """
    X32 = np.asarray(X, dtype=np.float32)
    gamma32 = np.float32(gamma)
    params = [weights.copy(), offset.copy()]
    w32 = np.empty_like(weights, dtype=np.float32)
    b32 = np.empty_like(offset, dtype=np.float32)
    moments = [[np.zeros_like(p), np.zeros_like(p)] for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-7
    zx = np.empty((batch_size, weights.shape[1]), dtype=np.float32)
    zy = np.empty_like(zx)
    px = np.empty_like(zx)
    py = np.empty_like(zx)
    dzx = np.empty_like(zx)
    dzy = np.empty_like(zx)
    diff = np.empty((batch_size, X32.shape[1]), dtype=np.float32)
    target = np.empty((batch_size, 1), dtype=np.float32)
    nx = np.empty((batch_size, 1), dtype=np.float32)
    ny = np.empty((batch_size, 1), dtype=np.float32)
    approx = np.empty((batch_size, 1), dtype=np.float32)
    error = np.empty((batch_size, 1), dtype=np.float32)
    scale_err = np.float32(2.0 / batch_size)
    for step in range(1, num_steps + 1):
        x, y = X32[rng.randint(len(X32), size=(2, batch_size))]
        np.subtract(x, y, out=diff)
        np.square(diff, out=diff)
        diff.sum(axis=1, out=target[:, 0])
        target *= -gamma32
        np.exp(target, out=target)
        np.copyto(w32, params[0])
        np.copyto(b32, params[1])
        # Use np.dot rather than np.matmul/@ to avoid spurious Accelerate BLAS FPE warnings on macOS.
        np.dot(x, w32, out=zx)
        zx += b32
        np.dot(y, w32, out=zy)
        zy += b32
        np.cos(zx, out=px)
        np.cos(zy, out=py)
        np.square(px, out=dzx)
        dzx.sum(axis=1, out=nx[:, 0])
        np.sqrt(nx, out=nx)
        np.square(py, out=dzx)
        dzx.sum(axis=1, out=ny[:, 0])
        np.sqrt(ny, out=ny)
        # Prevent division by zero when the state norms are very small.
        eps_norm = np.float32(1e-8)
        np.maximum(nx, eps_norm, out=nx)
        np.maximum(ny, eps_norm, out=ny)
        px /= nx
        py /= ny
        np.multiply(px, py, out=dzx)
        dzx.sum(axis=1, out=approx[:, 0])
        # Gradient of the mean squared error through the normalization and the cosine.
        np.subtract(approx, target, out=error)
        error *= scale_err
        # -error * (py - approx * px) / nx * sin(zx) in the same order, in the buffers.
        np.sin(zx, out=dzx)
        np.sin(zy, out=dzy)
        np.multiply(approx, px, out=zx)
        np.subtract(py, zx, out=zx)
        zx *= -error
        zx /= nx
        dzx *= zx
        np.multiply(approx, py, out=zy)
        np.subtract(px, zy, out=zy)
        zy *= -error
        zy /= ny
        dzy *= zy
        # The divisions above re-use nx, ny which already have the epsilon floor.
        grads = [np.dot(x.T, dzx) + np.dot(y.T, dzy), dzx.sum(axis=0) + dzy.sum(axis=0)]
        lr = learning_rate + (1e-7 - learning_rate) * (step - 1) / num_steps
        for idx, (grad, (m, v)) in enumerate(zip(grads, moments, strict=True)):
            m += (1 - beta1) * (grad - m)
            v += (1 - beta2) * (grad**2 - v)
            params[idx] -= lr * (m / (1 - beta1**step)) / (np.sqrt(v / (1 - beta2**step)) + eps)

    return params[0], params[1]


class Inqmad(BaseModel):
    r"""Scores each instance by its negated density under a density matrix of adaptive Fourier features that forgets old normal instances (Inqmad) :cite:`gallego2022inqmad`.

    Inqmad stands for incremental quantum measurement anomaly detection. Each instance is mapped to a state :math:`\psi` with adaptive Fourier features, and its density is the quantum measurement :math:`\hat{f}(x) = \psi^\top \rho \psi` of the paper's Eq. 3 (without its normalization constant). The anomaly score is the negated density, so higher scores mean more anomalous instances. The model follows the paper's Algorithms 1 and 2:

    1. The first ``initial_size`` instances form the initial sample. Once it is complete, the model min-max scales every instance with the sample's per-feature minimum and range, since the paper assumes inputs in :math:`[0, 1]^d` and the authors' code scales them this way. Then it fits the adaptive Fourier features to the Gaussian kernel (Section 3.1), :math:`\rho` becomes the mean of their :math:`\psi \psi^\top` (Eq. 2) and the threshold :math:`\tau` is the ``beta`` quantile of their densities under it.
    2. Each later instance is scored against :math:`\rho_t` before it is fitted. When it is fitted and its density is at least :math:`\tau`, so that it is classified as normal, the update is :math:`\rho_{t+1} = (1 - \alpha) \rho_t + \alpha \psi \psi^\top` (Eq. 4). Instances below :math:`\tau` leave :math:`\rho` unchanged. Unlike the paper, a density counts as at least :math:`\tau` up to a relative tolerance of 1e-12, so that floating-point rounding does not make a repeat of an initial instance at the threshold an anomaly. The tolerance is far below the density gap of an instance that differs from the initial ones, so such an instance stays an anomaly.

    While the initial sample fills up, an instance is scored by the density that the paper's estimate approximates, the mean of :math:`k(x, x_i)^2` over the instances :math:`x_i` of the sample so far, where :math:`k` is the Gaussian kernel and the instances are scaled with the minimum and range of the sample so far. Before anything has been fitted, the density is 0 and the score is 0.0, the most anomalous possible score. The paper's Algorithm 1 applies the :math:`\alpha` update to the initial sample as well, but its Eq. 2 and the authors' code average it uniformly, which this implementation follows. The authors' code also scores :math:`\|\rho \psi\|^2 = \psi^\top \rho^2 \psi` instead of Eq. 3.

    The adaptive Fourier features start as random Fourier features of the kernel. They are then fitted with gradient descent to minimize the squared error between the kernel and the inner product of the states, on random pairs drawn from the scaled initial sample plus points drawn uniformly from :math:`[-0.5, 1.5]^d`: as in the paper, enough of them to make 10,000 points if the sample has fewer than 1,000 instances, and twice the sample size otherwise. The paper does not give the optimizer's schedule, so this follows the authors' code: 50 Adam steps of 1,024 pairs, with the learning rate decaying linearly to 1e-7.

    The defaults use 2000 features, a bandwidth :math:`\sigma = 1` in the middle of the paper's per-dataset values (0.1 to 4), and an initial sample of 500 instances for better robustness on streams with sparse anomalies. A smaller ``sigma`` makes the density more local. The paper tunes ``alpha`` per dataset and does not report ``beta``. The default ``alpha`` keeps a memory of about a hundred normal instances, and the default ``beta`` is PyOD's default contamination.

    Args:
        input_shape (int): Number of features. Must be an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1. Every instance must be an array of shape (input_shape,) or (1, input_shape), or `ValueError` is raised before the model changes.
        dim_x (int): Random Fourier features dimension, the paper's :math:`D`. Must be an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1 (Default=2000).
        sigma (float): Bandwidth of the Gaussian kernel :math:`k(x, y) = \exp(-\|x - y\|^2 / (2 \sigma^2))` on the scaled instances. Must be a positive real number (Default=1.0).
        initial_size (int): Number of instances in the initial sample, the paper's :math:`n`. Must be an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1 (Default=500).
        alpha (float): Forgetting rate of the update, the weight of each new normal instance in :math:`\rho`. A larger value forgets old instances faster. Must be a real number between 0 and 1 (Default=0.01).
        beta (float): Expected proportion of anomalies, the quantile of the initial sample's densities that becomes the threshold :math:`\tau`. Must be a real number between 0 and 1 (Default=0.1).
        learning_rate (float): Initial learning rate of the adaptive Fourier features fit, the paper's :math:`lr_{base}`. Must be a positive real number (Default=1e-3).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the random Fourier features, the uniform points and the pairs of the fit. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import Inqmad
        >>> rng = np.random.default_rng(0)
        >>> model = Inqmad(input_shape=3, dim_x=32, initial_size=20, random_state=0)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(30, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    def __init__(
        self,
        input_shape: int,
        dim_x: int = 2000,
        sigma: float = 1.0,
        initial_size: int = 500,
        alpha: float = 0.01,
        beta: float = 0.1,
        learning_rate: float = 1e-3,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        input_shape = _int_at_least(input_shape, "input_shape", 1)
        dim_x = _int_at_least(dim_x, "dim_x", 1)
        self.initial_size = _int_at_least(initial_size, "initial_size", 1)
        self.alpha = _unit_interval(alpha, "alpha")
        self.beta = _unit_interval(beta, "beta")
        sigma = _finite_float(sigma, "sigma")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        self.gamma = 1 / (2 * sigma**2)
        self.learning_rate = _finite_float(learning_rate, "learning_rate")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        self._input_shape = input_shape
        self.rng = check_random_state(random_state)
        mt_state = _kernels.mt_state_from_random_state(self.rng)
        # For dim_x > 256 in auto mode, NumPy/SciPy BLAS (dsymv/dsyr/sgemm) outperforms the
        # single-threaded Rust matrix kernel; "rust" and "verify" always use InqmadEngine.
        self._rust_engine = (
            _kernels.InqmadEngine(
                input_shape=input_shape,
                dim_x=dim_x,
                sigma=sigma,
                initial_size=self.initial_size,
                alpha=self.alpha,
                beta=self.beta,
                learning_rate=self.learning_rate,
                seed=0,
                mt_keys=mt_state[0],
                mt_pos=mt_state[1],
                mt_has_gauss=mt_state[2],
                mt_gauss=mt_state[3],
            )
            if _kernels.should_use_rust(None, _kernels.InqmadEngine)
            and (dim_x <= 256 or _kernels.get_backend() in ("rust", "verify"))
            else None
        )
        sampler = RBFSampler(gamma=self.gamma, n_components=dim_x, random_state=self.rng)
        sampler.fit(np.zeros((1, input_shape)))
        self.weights = sampler.random_weights_
        self.offset = sampler.random_offset_
        # The initial sample, until it is complete; then the scaling, rho and tau replace it.
        self._initial_buf: NDArray[np.float64] | None = np.empty(
            (self.initial_size, input_shape), dtype=np.float64
        )
        self._initial_len = 0
        self._warmup_min: NDArray[np.float64] | None = None
        self._warmup_max: NDArray[np.float64] | None = None
        self.feature_min: NDArray[np.float64] | None = None
        self.feature_range: NDArray[np.float64] | None = None
        self._states_buf: NDArray[np.float64] | None = None
        self._weights_buf: NDArray[np.float64] | None = None
        self._num_states = 0
        self._max_states = dim_x
        self._psi_buf: NDArray[np.float64] = np.empty(dim_x, dtype=np.float64)
        self._proj_buf: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._rho: NDArray[np.float64] | None = None
        self._rho_scale = 1.0
        self._rho_dirty = False
        self._py_tau: float | None = None

    @property
    def tau(self) -> float | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            val: float | None = self._rust_engine.tau
            return val
        return self._py_tau

    @tau.setter
    def tau(self, value: float | None) -> None:
        self._py_tau = value

    @property
    def initial(self) -> NDArray[np.float64] | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            res: NDArray[np.float64] | None = self._rust_engine.get_initial()
            return res
        if self._initial_buf is None:
            return None
        return self._initial_buf[: self._initial_len]

    @initial.setter
    def initial(self, value: NDArray[np.float64] | None) -> None:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr_rs = None if value is None else np.ascontiguousarray(value, dtype=np.float64)
            self._rust_engine.set_initial(arr_rs)
        if value is None:
            self._initial_buf = None
            self._initial_len = 0
            self._warmup_min = None
            self._warmup_max = None
            return
        arr = np.asarray(value, dtype=np.float64)
        cap = max(self.initial_size, len(arr))
        buf = np.empty((cap, arr.shape[1]), dtype=np.float64)
        buf[: len(arr)] = arr
        self._initial_buf = buf
        self._initial_len = len(arr)
        if len(arr) > 0:
            self._warmup_min = arr.min(axis=0)
            self._warmup_max = arr.max(axis=0)
        else:
            self._warmup_min = None
            self._warmup_max = None

    def _materialize_rho(self) -> None:
        """Materializes the symmetric ``(dim_x, dim_x)`` density matrix ``_rho`` from any buffered states or pending triangular updates."""
        if self._states_buf is not None:
            weights_buf = self._weights_buf
            if weights_buf is None:
                raise RuntimeError("Inqmad state buffer weights are not initialized.")
            states = self._states_buf[: self._num_states]
            weights = weights_buf[: self._num_states] * self._rho_scale
            self._rho = np.dot(states.T * weights, states)
            self._states_buf = None
            self._weights_buf = None
            self._num_states = 0
            self._rho_scale = 1.0
            self._rho_dirty = False
        elif self._rho is not None and self._rho_dirty:
            if not math.isclose(self._rho_scale, 1.0):
                self._rho *= self._rho_scale
                self._rho_scale = 1.0
            i, j = np.triu_indices_from(self._rho, k=1)
            self._rho[i, j] = self._rho[j, i]
            self._rho_dirty = False

    @property
    def rho(self) -> NDArray[np.float64] | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            res: NDArray[np.float64] | None = self._rust_engine.get_rho()
            return res
        self._materialize_rho()
        return self._rho

    @rho.setter
    def rho(self, value: NDArray[np.float64] | None) -> None:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr = None if value is None else np.ascontiguousarray(value, dtype=np.float64)
            self._rust_engine.set_rho(arr)
        self._states_buf = None
        self._weights_buf = None
        self._num_states = 0
        self._rho = None if value is None else np.ascontiguousarray(value, dtype=np.float64)
        self._rho_scale = 1.0
        self._rho_dirty = False

    def _instance(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """``X`` as a 1-D ``(num_features,)`` float64 vector, or raises if it is not one instance of the fitted feature count."""
        num_features = self.weights.shape[0]
        arr = np.asarray(X)
        if arr.shape not in ((num_features,), (1, num_features)):
            raise ValueError(
                f"Inqmad expects one instance of shape ({num_features},) or (1, {num_features}), got an array of shape {arr.shape}."
            )

        return np.asarray(arr, dtype=np.float64).reshape(num_features)

    @staticmethod
    def _min_range(X: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The per-feature minimum and range of the rows of ``X``, with a zero range replaced by 1 as in scikit-learn's MinMaxScaler."""
        feature_range = np.ptp(X, axis=0)
        return X.min(axis=0), np.where(feature_range == 0, 1.0, feature_range)

    def _warmup_density(self, X: NDArray[np.float64]) -> float:
        """Compute kernel density against the warmup sample before adaptive features fit."""
        if self._initial_len == 0:
            return 0.0
        if self._initial_buf is None or self._warmup_min is None or self._warmup_max is None:
            raise RuntimeError("Inqmad warmup buffers are not initialized.")
        span = self._warmup_max - self._warmup_min
        feature_range = np.where(span == 0, 1.0, span)
        diff = (self._initial_buf[: self._initial_len] - X) / feature_range
        sq_dists = np.einsum("ij,ij->i", diff, diff)
        return float(np.exp(-2 * self.gamma * sq_dists).mean())

    def _measure(self, X: NDArray[np.float64]) -> tuple[NDArray[np.float64] | None, float]:
        """The state of the 1-D instance ``X`` (None before rho exists) and its density."""
        if self._rho is None and self._states_buf is None:
            return None, self._warmup_density(X)
        if self.feature_min is None or self.feature_range is None:
            raise RuntimeError("Inqmad feature scaling bounds are not initialized.")

        scaled = (X - self.feature_min) / self.feature_range
        dim_x = self.weights.shape[1]
        psi = self._psi_buf
        if psi.shape[0] != dim_x:
            psi = np.empty(dim_x, dtype=np.float64)
            self._psi_buf = psi
        np.dot(scaled, self.weights, out=psi)
        psi += self.offset
        np.cos(psi, out=psi)
        psi /= float(np.sqrt(ddot(psi, psi)))

        if self._states_buf is not None:
            if self._weights_buf is None:
                raise RuntimeError("Inqmad state buffer weights are not initialized.")
            k = self._num_states
            if self._proj_buf.shape[0] < k:
                self._proj_buf = np.empty(len(self._states_buf), dtype=np.float64)
            proj = self._proj_buf[:k]
            np.dot(self._states_buf[:k], psi, out=proj)
            np.square(proj, out=proj)
            return psi, self._rho_scale * float(ddot(self._weights_buf[:k], proj))

        if self._rho is None:
            raise RuntimeError("Inqmad density matrix is not initialized.")
        return psi, float(ddot(psi, dsymv(self._rho_scale, self._rho.T, psi)))

    def _finalize_warmup(self, initial_buf: NDArray[np.float64]) -> None:
        """Fit adaptive Fourier features and initialize the density matrix after warmup completes."""
        if self._warmup_min is None or self._warmup_max is None:
            raise RuntimeError("Inqmad warmup min/max trackers are not initialized.")
        raw_initial = initial_buf[: self._initial_len]
        span = self._warmup_max - self._warmup_min
        self.feature_min = self._warmup_min
        self.feature_range = np.where(span == 0, 1.0, span)
        initial = (raw_initial - self.feature_min) / self.feature_range
        n, d = initial.shape
        num_uniform = 10_000 - n if n < 1000 else 2 * n
        adapt_data = np.empty((n + num_uniform, d), dtype=np.float64)
        adapt_data[:n] = initial
        adapt_data[n:] = self.rng.uniform(-0.5, 1.5, size=(num_uniform, d))
        self.weights, self.offset = _adapt_features(
            adapt_data,
            self.weights,
            self.offset,
            self.gamma,
            self.learning_rate,
            self.rng,
        )
        states = _states(initial, self.weights, self.offset)
        gram = np.dot(states, states.T)
        np.square(gram, out=gram)
        densities = gram.mean(axis=1)
        self.tau = float(np.quantile(densities, self.beta))
        dim_x = self.weights.shape[1]
        self._max_states = dim_x
        if n <= dim_x:
            cap = min(dim_x, max(n * 2, 512))
            self._states_buf = np.empty((cap, dim_x), dtype=np.float64)
            self._weights_buf = np.empty(cap, dtype=np.float64)
            self._proj_buf = np.empty(cap, dtype=np.float64)
            self._states_buf[:n] = states
            self._weights_buf[:n] = 1.0 / n
            self._num_states = n
            self._rho_scale = 1.0
        else:
            self._rho = dsyrk(1.0 / n, states, trans=1).T
            self._rho_scale = 1.0
            self._rho_dirty = True
        self.initial = None

    def _append_warmup(self, X: NDArray[np.float64]) -> None:
        """Record one instance in the warmup buffer and finalize once `initial_size` is reached."""
        initial_buf = self._initial_buf
        if initial_buf is None:
            raise RuntimeError("Inqmad warmup buffer is not initialized.")
        idx = self._initial_len
        initial_buf[idx] = X
        if idx == 0:
            self._warmup_min = X.copy()
            self._warmup_max = X.copy()
        elif self._warmup_min is not None and self._warmup_max is not None:
            np.minimum(self._warmup_min, X, out=self._warmup_min)
            np.maximum(self._warmup_max, X, out=self._warmup_max)
        self._initial_len = idx + 1
        if self._initial_len == self.initial_size:
            self._finalize_warmup(initial_buf)

    def _update_states_buffer(self, psi: NDArray[np.float64]) -> None:
        """Append one rank-1 normal state update into the low-rank buffer."""
        states_buf = self._states_buf
        weights_buf = self._weights_buf
        if states_buf is None or weights_buf is None:
            raise RuntimeError("Inqmad state buffer is not initialized.")
        if self._num_states == len(states_buf):
            new_cap = min(self._max_states, len(states_buf) * 2)
            new_states = np.empty((new_cap, states_buf.shape[1]), dtype=np.float64)
            new_states[: self._num_states] = states_buf
            states_buf = new_states
            self._states_buf = new_states
            new_weights = np.empty(new_cap, dtype=np.float64)
            new_weights[: self._num_states] = weights_buf
            weights_buf = new_weights
            self._weights_buf = new_weights
            self._proj_buf = np.empty(new_cap, dtype=np.float64)
        self._rho_scale *= 1.0 - self.alpha
        if self._rho_scale < 1e-100:
            weights_buf[: self._num_states] *= self._rho_scale
            self._rho_scale = 1.0
        states_buf[self._num_states] = psi
        weights_buf[self._num_states] = self.alpha / self._rho_scale
        self._num_states += 1

    def _update_dense_rho(self, psi: NDArray[np.float64]) -> None:
        """Apply a symmetric rank-1 update directly into the dense density matrix."""
        if self._states_buf is not None:
            self._materialize_rho()
        if self._rho is None:
            raise RuntimeError("Inqmad density matrix is not initialized.")
        self._rho_scale *= 1.0 - self.alpha
        if self._rho_scale < 1e-100:
            self._rho *= self._rho_scale
            self._rho_scale = 1.0
        # self._rho.T is Fortran-contiguous, so dsyr updates its upper triangle (the lower
        # triangle of self._rho) in place, which dsymv(self._rho_scale, self._rho.T, psi) reads.
        dsyr(self.alpha / self._rho_scale, psi, a=self._rho.T, overwrite_a=1)
        self._rho_dirty = True

    def _fit(self, X: NDArray[np.float64], psi: NDArray[np.float64] | None, density: float) -> None:
        if self._rho is None and self._states_buf is None:
            self._append_warmup(X)
            return
        if self.tau is None or density < self.tau * (1.0 - 1e-12) or self.alpha <= 0.0:
            return
        if psi is None:
            raise RuntimeError("Inqmad quantum state vector is missing.")
        if math.isclose(self.alpha, 1.0):
            self.rho = np.ascontiguousarray(np.outer(psi, psi), dtype=np.float64)
        elif self._states_buf is not None and self._num_states < self._max_states:
            self._update_states_buffer(psi)
        else:
            self._update_dense_rho(psi)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> Inqmad:
        """Updates the model with the next instance: adds it to the initial sample, or, once the sample is complete, adds it to the density matrix if its density is at least the threshold.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.

        Raises:
            ValueError: If `X` is not of shape (input_shape,) or (1, input_shape). The model is left unchanged.
        """
        X = self._instance(X)
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if _kernels._verify_active:
                self._fit_partial_py(arr)
            return self
        return self._fit_partial_py(X)

    def _fit_partial_py(self, X: NDArray[np.float64]) -> Inqmad:
        if self._rho is None and self._states_buf is None:
            self._fit(X, None, 0.0)
        else:
            self._fit(X, *self._measure(X))

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The negative of the estimated density for the input instance, as a Python float. Higher scores (lower estimated density) represent more anomalous instances. Before anything has been fitted, the density is 0 and the score is 0.0, the most anomalous possible score.

        Raises:
            ValueError: If `X` is not of shape (input_shape,) or (1, input_shape).
        """
        X = self._instance(X)
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if _kernels._verify_active:
                s_py = float(-self._measure(arr)[1])
                assert abs(s_rs - s_py) <= 1e-6, f"Inqmad score mismatch: {s_rs} vs {s_py}"
            return s_rs
        return -self._measure(X)[1]

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        r"""Scores the next instance against the density matrix :math:`\rho_t` (or the initial sample) before it, and then fits it, as in the paper's Algorithm 2. The instance's own state therefore does not add to its density.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit and score.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            float: The anomalousness score of the input instance, as in `score_partial`, so 0.0 for the first instance.

        Raises:
            ValueError: If `X` is not of shape (input_shape,) or (1, input_shape). The model is left unchanged.
        """
        X = self._instance(X)
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        psi, density = self._measure(X)
        self._fit(X, psi, density)
        score = float(-density)
        if self._rust_engine is not None and _kernels._verify_active:
            s_rs = float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
            assert abs(s_rs - score) <= 1e-6, f"Inqmad fit_score mismatch: {s_rs} vs {score}"
        return score

    def fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> Inqmad:
        """Fits all instances in ``X`` sequentially."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, expected_cols=self._input_shape
                )
            )
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Scores all instances in ``X`` without changing model state."""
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

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        """Scores and fits all instances in ``X`` in prequential order."""
        if (
            self._rust_engine is not None
            and (
                arr := _kernels.prepare_batch_2d(
                    self._rust_engine, X, y, expected_cols=self._input_shape
                )
            )
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
