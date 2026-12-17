from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import norm, solve
from sklearn.utils import check_random_state

from pysad import _kernels
from pysad.core.base_model import BaseModel


class FRAHST(BaseModel):
    r"""Fast rank-adaptive row-Householder subspace tracking :cite:`teixeira2010data`.

    FRAHST tracks an orthonormal basis of the principal subspace of uncentered
    input. Figure 1 updates this basis with a Householder reflection. The rank
    starts at one. Two exponentially weighted energies track the input and its
    projection onto the previous basis. If the captured fraction falls below
    ``energy_low``, the model adds the normalized residual of the updated basis.
    If the fraction exceeds ``energy_high``, it removes the last basis vector.

    The score is the binary alarm from Figure 2. A rank increase scores one,
    except on the first instance or directly after another rank increase.
    Other instances score zero. ``score_partial`` computes the next transition
    without learning. ``fit_partial`` applies it. These alarms detect changes
    in correlation, rather than isolated large values within the learned subspace.
    Use a scaler or shingling before this model when the stream needs them.

    ``basis_`` holds the learned basis, with shape ``(num_features, rank_)``.
    ``rank_`` stays between one and the number of features.
    For n features and rank r, memory costs :math:`O(nr + r^2)`.
    Each transition costs :math:`O(nr + r^3)`, independent of stream length.

    Implementation choices and deviations from the paper:

    - This class uses the direct solve in Figure 1. It omits the optional QR updates in Section 3.4, so the rank cost is cubic.
    - Initialization draws one normal vector and normalizes it. ``random_state`` controls this draw. The initial S-matrix uses sigma = 1e-4.
    - Zero inputs leave the model unchanged, as in Section 3.3. For nonzero inputs with zero residual, this class skips only the reflection. It still applies equations 13c and 13k-13u. Skipping the entire transition as Section 3.3 suggests locks the model at full rank.
    - The reflection threshold is sqrt(machine epsilon) times the input energy, so that it does not depend on the unit of the input. Rank growth uses the same threshold. A second projection removes rounding error from the new direction before normalization.
    - If rounding leaves no residual direction after the basis update, the model skips rank growth. It does not append an arbitrary direction.
    - The paper reports alarms after fitting. This class predicts the same alarm before fitting to follow the PySAD score API. Before initialization, it returns zero.

    The unlicensed ``MrKriss/Old-PhD-Code`` reference also continues rank updates
    without a reflection. This class follows Figure 1 instead of its extra
    previous-reflection term. It uses the unnormalized residual energy in S,
    random initialization, and Figure 2 alarm suppression. The reference uses
    a normalized residual in S and offers identity initialization.

    Args:
        alpha (float): Forgetting factor for both energies and the subspace update (Default=0.96).
        energy_low (float): Lower captured-energy fraction that triggers rank growth (Default=0.96).
        energy_high (float): Upper captured-energy fraction that triggers rank reduction (Default=0.98).
        random_state (int, np.random.RandomState or None): Seed or generator for the initial basis. None uses NumPy's global generator (Default=None).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import FRAHST
        >>> model = FRAHST(random_state=0)
        >>> _ = model.fit_score(np.tile([1.0, 0.0, 0.0], (10, 1)))
        >>> model.score_partial(np.array([0.0, 5.0, 0.0])) >= model.score_partial(np.array([1.0, 0.0, 0.0]))
        True
    """

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "decision"

    def __init__(
        self,
        alpha: float = 0.96,
        energy_low: float = 0.96,
        energy_high: float = 0.98,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between zero and one.")
        if not 0.0 < energy_low < energy_high < 1.0:
            raise ValueError("Energy fractions must satisfy 0 < energy_low < energy_high < 1.")
        self.alpha = alpha
        self.energy_low = energy_low
        self.energy_high = energy_high
        self.random_state = random_state
        self.rng_ = check_random_state(random_state)
        self._py_basis: NDArray[np.float64] | None = None
        self.s_ = np.array([[1e-4]])
        self._py_rank = 1
        self._py_energy = 0.0
        self._py_captured_energy = 0.0
        self._py_count = 0
        self._py_last_increase = 0
        self._rust_engine = (
            _kernels.FrahstEngine(
                alpha=float(alpha),
                energy_low=float(energy_low),
                energy_high=float(energy_high),
                seed=0,
            )
            if _kernels.should_use_rust(None, _kernels.FrahstEngine)
            else None
        )
        self._rng_synced = False
        if self._rust_engine is not None and random_state is not None:
            self._rust_engine.set_mt_state(*_kernels.mt_state_from_random_state(random_state))
            self._rng_synced = True

    @property
    def basis_(self) -> NDArray[np.float64] | None:
        if self._rust_engine is not None and not _kernels._verify_active:
            dim = int(self._rust_engine.dim)
            if dim == 0:
                return None
            rank = int(self._rust_engine.rank)
            arr: NDArray[np.float64] = np.asarray(
                self._rust_engine.basis(), dtype=np.float64
            ).reshape(dim, rank)
            return arr
        return self._py_basis

    @basis_.setter
    def basis_(self, value: NDArray[np.float64] | None) -> None:
        self._py_basis = value

    @property
    def rank_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.rank)
        return self._py_rank

    @rank_.setter
    def rank_(self, value: int) -> None:
        self._py_rank = int(value)

    @property
    def energy_(self) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.energy)
        return self._py_energy

    @energy_.setter
    def energy_(self, value: float) -> None:
        self._py_energy = float(value)

    @property
    def captured_energy_(self) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.captured_energy)
        return self._py_captured_energy

    @captured_energy_.setter
    def captured_energy_(self, value: float) -> None:
        self._py_captured_energy = float(value)

    @property
    def count_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.count)
        return self._py_count

    @count_.setter
    def count_(self, value: int) -> None:
        self._py_count = int(value)

    @property
    def last_increase_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.last_increase)
        return self._py_last_increase

    @last_increase_.setter
    def last_increase_(self, value: int) -> None:
        self._py_last_increase = int(value)

    def _step(
        self, X: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, bool]:
        """Computes Figure 1 without changing the current state."""
        if self._py_basis is None:
            raise RuntimeError("Basis is not initialized.")
        Q = self._py_basis
        h = Q.T.dot(X)
        energy = float(X.dot(X))
        captured = float(h.dot(h))
        residual_energy = energy - captured
        tolerance = np.sqrt(np.finfo(float).eps) * energy
        if energy == 0.0:
            return Q, self.s_, self._py_energy, self._py_captured_energy, False

        S = self.alpha * self.s_ + np.outer(h, h)
        if residual_energy > tolerance:
            Q, S = self._reflect(X, Q, h, S, residual_energy)
        energy = self.alpha * self._py_energy + energy
        captured = self.alpha * self._py_captured_energy + captured

        increase = False
        if captured < self.energy_low * energy and self._py_rank < X.size:
            residual = X - Q.dot(Q.T.dot(X))
            # A second projection removes rounding error before normalization.
            residual -= Q.dot(Q.T.dot(residual))
            length = norm(residual)
            if length * length > tolerance:
                Q = np.column_stack((Q, residual / length))
                expanded = np.zeros((self._py_rank + 1, self._py_rank + 1))
                expanded[:-1, :-1] = S
                expanded[-1, -1] = length * length
                S = expanded
                increase = True
        elif captured > self.energy_high * energy and self._py_rank > 1:
            Q = Q[:, :-1].copy()
            S = S[:-1, :-1].copy()
        return Q, S, energy, captured, increase

    @staticmethod
    def _reflect(
        X: NDArray[np.float64],
        Q: NDArray[np.float64],
        h: NDArray[np.float64],
        S: NDArray[np.float64],
        residual_energy: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Applies the Householder reflection in equations 13d-13j."""
        root = np.sqrt(residual_energy)
        b = solve(S.T, root * h, check_finite=False)
        # Equations 13e-13j. hypot avoids squaring a large solve result.
        length = np.hypot(1.0, norm(b))
        phi = np.sqrt(0.5 + 0.5 / length)
        delta = phi / root
        v = -(b / length) / (2.0 * phi)
        S -= np.outer(v / delta, h)
        e = delta * X - Q.dot(delta * h - v)
        Q = Q - 2.0 * np.outer(e, v)
        return Q, S

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> FRAHST:
        """Updates the subspace and its rank with one instance.

        Args:
            X (np.ndarray): Input with shape (num_features,).
            y (int or None): Unused label (Default=None).

        Returns:
            FRAHST: The updated model.
        """
        if self._rust_engine is not None:
            _kernels.sync_rust_rng(self, self._rust_engine)
            arr = _kernels.as_1d_f64(X)
            self._rust_engine.fit_partial(arr)
            if not _kernels._verify_active:
                return self
        return self._fit_partial_py(X)

    def _fit_partial_py(self, X: NDArray[np.float64]) -> FRAHST:
        if self._py_basis is None:
            basis = self.rng_.normal(size=(X.size, 1))
            self._py_basis = basis / norm(basis)
        self._py_basis, self.s_, self._py_energy, self._py_captured_energy, increase = self._step(X)
        self._py_rank = self._py_basis.shape[1]
        self._py_count += 1
        if increase:
            self._py_last_increase = self._py_count
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Returns the next rank-increase alarm without learning.

        Args:
            X (np.ndarray): Input with shape (num_features,).

        Returns:
            float: Decision score: ``1.0`` for an unsuppressed rank increase, otherwise ``0.0``.
                Higher scores indicate more anomalous rank behavior.
        """
        if self._rust_engine is not None:
            arr = _kernels.as_1d_f64(X)
            s_rs = float(self._rust_engine.score_partial(arr))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_partial_py(arr)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"FRAHST verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_partial_py(X)

    def _score_partial_py(self, X: NDArray[np.float64]) -> float:
        if self._py_basis is None or self._py_count + 1 <= self._py_last_increase + 1:
            return 0.0
        return float(self._step(X)[-1])

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one instance in prequential order."""
        if self._rust_engine is not None and not _kernels._verify_active:
            _kernels.sync_rust_rng(self, self._rust_engine)
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> FRAHST:
        """Fits a batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, require_finite=True))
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
            _kernels.sync_rust_rng(self, self._rust_engine)
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
