from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import gaussian_kde

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel, _has_nan
from pysad.utils.window import RingBuffer


def _normalize_window_and_point(
    W: NDArray[np.float64], x: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalizes the sliding window and query point by feature-wise mean and std.

    Args:
        W (np.ndarray): Sliding window observations of shape (N, d).
        x (np.ndarray): Query observation of shape (d,).

    Returns:
        tuple[np.ndarray, np.ndarray]: Normalized window of shape (N, d) and
            normalized query point of shape (d,).
    """
    mu = np.mean(W, axis=0)
    sigma = np.std(W, axis=0)
    zero_std = sigma < 1e-12
    scale = np.where(zero_std, 1.0, sigma)

    W_norm = (W - mu) / scale
    x_norm = (x - mu) / scale
    # Ensure constant dimensions are exactly 0.0 when query equals the window mean
    if np.any(zero_std):
        exact_zero = np.isclose(x - mu, 0.0, atol=1e-12)
        x_norm[zero_std & exact_zero] = 0.0
        W_norm[:, zero_std] = 0.0

    return W_norm, x_norm


def _select_reference_set(
    W_norm: NDArray[np.float64], x_norm: NDArray[np.float64], k: int, s: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Selects the reference set using Shared Nearest Neighbor (SNN) similarity.

    1. Identifies the k nearest neighbors of x_norm in W_norm.
    2. Computes the shared nearest neighbor similarity between x_norm and each candidate.
    3. Ranks candidates deterministically (higher SNN similarity, smaller distance, smaller index).
    4. Selects the top s candidates to form the reference set S.

    When ``s_eff == k_eff`` every candidate is selected, so SNN ranking cannot change the
    reference set and the function returns the k nearest neighbors directly. The downstream
    mean and covariance are permutation-invariant, so candidate order does not matter.

    Args:
        W_norm (np.ndarray): Normalized window observations of shape (N, d).
        x_norm (np.ndarray): Normalized query point of shape (d,).
        k (int): Number of nearest neighbors.
        s (int): Size of the reference set.

    Returns:
        tuple[np.ndarray, np.ndarray]: Reference set S of shape (s_eff, d) and
            their corresponding indices in W_norm.
    """
    n_samples = len(W_norm)
    k_eff = min(k, n_samples)
    s_eff = min(s, k_eff)

    dists_to_x = np.linalg.norm(W_norm - x_norm, axis=1)
    cand_indices = np.argsort(dists_to_x, kind="stable")[:k_eff]

    # All candidates are selected, so SNN ranking cannot change the reference set.
    if s_eff == k_eff:
        return W_norm[cand_indices], cand_indices

    # Compute pairwise distances between candidate points and all window points.
    cand_points = W_norm[cand_indices]
    pair_dists = cdist(cand_points, W_norm)

    # k nearest window points of each candidate, over the whole window.
    nn_indices = np.argsort(pair_dists, axis=1, kind="stable")[:, :k_eff]
    is_candidate = np.zeros(n_samples, dtype=bool)
    is_candidate[cand_indices] = True
    snn_sims = is_candidate[nn_indices].sum(axis=1)

    # Deterministic order: higher SNN similarity, smaller distance to x, smaller index.
    order = np.lexsort((cand_indices, dists_to_x[cand_indices], -snn_sims))
    selected = cand_indices[order][:s_eff]

    return W_norm[selected], selected


def _calculate_feature_relevance(
    ref_set: NDArray[np.float64], x_norm: NDArray[np.float64], theta: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Calculates angle-based feature relevance and selects the relevant subspace.

    For each dimension j, the relevance is defined by the absolute cosine of the angle
    between the directional displacement vector (x_norm - center(ref_set)) and the
    coordinate axis j. Dimensions with relevance exceeding (1 + theta) * mean_relevance
    are selected. If no dimensions meet this threshold, all dimensions are retained.

    Args:
        ref_set (np.ndarray): Reference set observations of shape (s, d).
        x_norm (np.ndarray): Normalized query point of shape (d,).
        theta (float): Relevance threshold multiplier.

    Returns:
        tuple[np.ndarray, np.ndarray]: Feature relevance array of shape (d,) and
            the 1D array of selected feature indices.
    """
    d = len(x_norm)
    c_s = np.mean(ref_set, axis=0)
    v = x_norm - c_s
    v_norm = float(np.linalg.norm(v))

    selected_subspace: NDArray[np.int64]

    if v_norm < 1e-12:
        relevance = np.full(d, 1.0 / d, dtype=np.float64)
        selected_subspace = np.arange(d, dtype=np.int64)
        return relevance, selected_subspace

    # Angle between v and standard basis vector e_j has cos(alpha_j) = v_j / ||v||
    relevance = np.abs(v) / v_norm
    mean_relevance = float(np.mean(relevance))
    threshold = (1.0 + theta) * mean_relevance

    selected_subspace = np.nonzero(relevance > threshold)[0].astype(np.int64)
    if len(selected_subspace) == 0:
        # Fall back to full space if no feature dominates by the threshold
        selected_subspace = np.arange(d, dtype=np.int64)

    return relevance, selected_subspace


def _calculate_local_outlier_score(
    ref_set: NDArray[np.float64], x_norm: NDArray[np.float64], subspace: NDArray[np.int64]
) -> float:
    """Calculates the Local Outlier Score (LOS) via normalized squared Mahalanobis distance.

    Projects the query point and reference set into the selected subspace and computes:
        LOS = (x_sub - c_sub)^T Sigma_{sub}^{-1} (x_sub - c_sub) / d_{sub}

    Uses Tikhonov regularization on the covariance matrix and solves via Cholesky
    decomposition with pseudoinverse fallback for singular or ill-conditioned matrices.

    Args:
        ref_set (np.ndarray): Reference set observations of shape (s, d).
        x_norm (np.ndarray): Normalized query point of shape (d,).
        subspace (np.ndarray): Selected subspace feature indices.

    Returns:
        float: Normalized squared Mahalanobis distance in the selected subspace.
    """
    d_sub = len(subspace)
    s_samples = len(ref_set)
    S_sub = ref_set[:, subspace]
    x_sub = x_norm[subspace]

    c_sub = np.mean(S_sub, axis=0)
    delta = x_sub - c_sub

    if s_samples > 1:
        cov = np.cov(S_sub, rowvar=False, ddof=1)
        if d_sub == 1:
            cov = np.array([[float(cov)]], dtype=np.float64)
    else:
        cov = np.eye(d_sub, dtype=np.float64)

    # Regularize covariance to guarantee positive-definiteness
    tr = float(np.trace(cov))
    eps = 1e-6 * max(1.0, tr / d_sub)
    cov_reg = cov + eps * np.eye(d_sub, dtype=np.float64)

    try:
        L = np.linalg.cholesky(cov_reg)
        y = np.linalg.solve(L, delta)
        d_m_sq = float(np.dot(y, y))
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov_reg)
        d_m_sq = float(delta @ inv_cov @ delta)

    return max(0.0, d_m_sq / d_sub)


def _kde_cdf(t: float, los_history: NDArray[np.float64], bandwidth: float) -> float:
    """Evaluate Gaussian KDE cumulative distribution function at ``t``."""
    return float(np.mean(ndtr((t - los_history) / bandwidth)))


def _kde_control_limit(
    los_history: NDArray[np.float64], confidence: float, h: float
) -> float | None:
    """Solve the KDE-based control limit, or return `None` when it cannot be solved.

    Finds the ``confidence`` quantile of the fitted Gaussian KDE on `los_history`
    with bandwidth `h` by bracketing the quantile and running Brent's method.

    Args:
        los_history (np.ndarray): 1D array of historical Local Outlier Scores in the window.
        confidence (float): Statistical confidence level 1 - gamma.
        h (float): KDE bandwidth from Scott's rule.

    Returns:
        float or None: Control limit threshold, or `None` when the quantile cannot be
            bracketed inside the search range.
    """
    low = float(np.min(los_history) - 5.0 * h)
    high = float(np.max(los_history) + 10.0 * h)
    cdf_low = _kde_cdf(low, los_history, h)
    cdf_high = _kde_cdf(high, los_history, h)
    while cdf_high < confidence and high < 1e6:
        high += 10.0 * h
        cdf_high = _kde_cdf(high, los_history, h)
    if cdf_low <= confidence <= cdf_high:
        solved = float(
            brentq(lambda t: _kde_cdf(t, los_history, h) - confidence, low, high, xtol=1e-5)
        )
        return max(0.0, solved)
    return None


def _calculate_control_limit(los_history: NDArray[np.float64], confidence: float) -> float:
    """Estimates the control limit using Gaussian Kernel Density Estimation (KDE).

    Finds the (1 - gamma) quantile of the fitted Gaussian KDE distribution on the
    window's Local Outlier Scores using Scott's bandwidth rule.

    Args:
        los_history (np.ndarray): 1D array of historical Local Outlier Scores in the window.
        confidence (float): Statistical confidence level 1 - gamma.

    Returns:
        float: Control limit threshold.
    """
    n_samples = len(los_history)
    if n_samples < 2:
        return float(np.max(los_history)) if n_samples == 1 else 0.0

    std_los = float(np.std(los_history))
    if std_los < 1e-12:
        # Constant or degenerate LOS distribution
        return float(np.max(los_history))

    try:
        kde = gaussian_kde(los_history, bw_method="scott")
        h = float(kde.factor * std_los)
        if h >= 1e-12:
            limit = _kde_control_limit(los_history, confidence, h)
            if limit is not None:
                return limit
    except Exception:
        pass
    return float(np.quantile(los_history, confidence))


class ABSAD(BaseModel):
    """Angle-Based Subspace Anomaly Detection (ABSAD) :cite:`zhang2017sliding`.

    ABSAD is an online anomaly detection algorithm designed for high-dimensional
    data streams. It addresses the curse of dimensionality and concept drift through:

    1. **Sliding Window Normalization (Stage A)**: Normalizes incoming points against
       the feature-wise mean and standard deviation of the current sliding window,
       handling zero-variance features safely without numerical instability.
    2. **Shared Nearest Neighbor (SNN) Reference Set (Stage B)**: Computes the SNN
       similarity between the incoming point's k-nearest neighbors and candidate window
       points to select a robust reference set of size ``num_references`` (s).
    3. **Angle-Based Feature Relevance (Stage C)**: Identifies the anomaly-relevant
       subspace by measuring the absolute cosine of the angle between the directional
       displacement vector (point to reference center) and coordinate axes. Features with
       relevance > (1 + theta) * mean_relevance are retained. If no features meet the threshold,
       all features are retained.
    4. **Local Outlier Score (LOS) (Stage D)**: Projects the observation and reference set
       into the selected subspace and computes the normalized squared Mahalanobis distance.
       Singular or ill-conditioned covariance matrices are stabilized with Tikhonov
       regularization and solved via Cholesky decomposition with pseudoinverse fallback.
    5. **KDE Control Limit (Stage E)**: Estimates the probability distribution of the
       window's LOS values using Gaussian Kernel Density Estimation (KDE) with Scott's
       bandwidth rule, and derives a dynamic control limit at the (1 - gamma) quantile
       via root-finding on the continuous mixture CDF.
    6. **Selective Window Update (Stage F)**: Only points with LOS <= control_limit are
       accepted into the window, preventing concept pollution from anomalous observations.

    Warm-up Behavior:
        The original paper initializes the first window offline from fault-free historical data.
        In PySAD, the window is initialized online from the first ``window_size`` streaming
        observations. During warm-up (while the window holds fewer than ``window_size`` instances),
        observations are accepted unconditionally into the window. Before at least
        ``max(2, num_references)`` observations have arrived, ``score_partial`` returns 0.0.
        The first statistical control limit becomes available once the window is full.

    Deviations from Original Paper:
        - Window Initialization: In PySAD, the window is initialized online from the first
          ``window_size`` streaming instances rather than requiring an offline fault-free dataset.
        - Bandwidth Selection: The paper omits the specific KDE bandwidth selection rule;
          this implementation employs Scott's rule and bounded Brent root-finding.
        - Nearest Neighbor Updates: Rather than incremental rank maintenance from Equations 12-15,
          neighbor structures are evaluated bounded by the sliding window size, ensuring deterministic
          behavior and avoiding cumulative precision drift across long streams.

    Computational Complexity:
        The per-instance scoring complexity is O(L * d + k * L + s * d_sub^2 + d_sub^3), where
        L is window_size, d is dimensionality, k is num_neighbors, s is num_references, and
        d_sub <= d is the selected subspace dimension. Memory usage is strictly bounded at
        O(L * d).

    Args:
        window_size (int): Size of the sliding window, L in the paper (Default=750).
        num_neighbors (int): Number of nearest neighbors for SNN search, k in the paper (Default=100).
        num_references (int): Size of the reference set, s in the paper. Must be <= num_neighbors (Default=100).
        theta (float): Feature relevance threshold multiplier, θ in the paper (Default=0.4).
        confidence (float): Statistical confidence level for the KDE control limit, 1 - γ in the paper (Default=0.99).

    Example:
        >>> from pysad.models import ABSAD
        >>> import numpy as np
        >>> model = ABSAD(window_size=100, num_neighbors=30, num_references=20)
        >>> X = np.random.RandomState(42).randn(120, 10)
        >>> scores = model.fit_score(X)
        >>> scores.shape
        (120,)
    """

    _short_stream_params = {"window_size": 10, "num_neighbors": 5, "num_references": 5}
    _rust_validates_1d_f64: ClassVar[bool] = True

    __bibtex__ = """
@article{zhang2017sliding,
  title={Sliding Window-Based Fault Detection From High-Dimensional Data Streams},
  author={Zhang, Liangwei and Lin, Jing and Karim, Ramin},
  journal={IEEE Transactions on Systems, Man, and Cybernetics: Systems},
  volume={47},
  number={2},
  pages={289--303},
  year={2017},
  publisher={IEEE},
  doi={10.1109/TSMC.2016.2625078}
}
"""

    def __init__(
        self,
        window_size: int = 750,
        num_neighbors: int = 100,
        num_references: int = 100,
        theta: float = 0.4,
        confidence: float = 0.99,
    ) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}.")
        if num_neighbors <= 0 or num_neighbors > window_size:
            raise ValueError(
                f"num_neighbors must be between 1 and window_size ({window_size}), got {num_neighbors}."
            )
        if num_references <= 0 or num_references > num_neighbors:
            raise ValueError(
                f"num_references must be between 1 and num_neighbors ({num_neighbors}), got {num_references}."
            )
        if theta < 0.0:
            raise ValueError(f"theta must be non-negative, got {theta}.")
        if not (0.0 < confidence < 1.0):
            raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

        self.window_size = window_size
        self.num_neighbors = num_neighbors
        self.num_references = num_references
        self.theta = theta
        self.confidence = confidence

        self._window: RingBuffer = RingBuffer(window_size)
        self._window_los: RingBuffer = RingBuffer(window_size)
        self._py_control_limit: float | None = None
        self._rust_engine = (
            _kernels.AbsadEngine(
                window_size=int(window_size),
                num_neighbors=int(num_neighbors),
                num_references=int(num_references),
                theta=float(theta),
                confidence=float(confidence),
            )
            if _kernels.should_use_rust(None, _kernels.AbsadEngine)
            else None
        )

    @property
    def control_limit_(self) -> float | None:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            cl = self._rust_engine.control_limit
            return None if cl is None else float(cl)
        return self._py_control_limit

    @control_limit_.setter
    def control_limit_(self, value: float | None) -> None:
        self._py_control_limit = value

    def _update_with_score(self, x: NDArray[np.float64], score: float) -> ABSAD:
        """Absorbs a precomputed instance into the sliding window.

        During warm-up the instance is accepted unconditionally. Once the window is full, the
        instance is accepted only when its score is within the statistical control limit. When
        the window becomes full the control limit is estimated from the stored scores.

        Args:
            x (np.float64 array of shape (num_features,)): The instance to absorb.
            score (float): The anomaly score of ``x``, computed before learning from it.

        Returns:
            ABSAD: self.
        """
        if len(self._window) < self.window_size:
            self._window.append(x)
            self._window_los.append(score)
            if len(self._window) == self.window_size:
                los_arr = self._window_los.to_array()
                valid_los = los_arr[max(2, self.num_references) :]
                self.control_limit_ = _calculate_control_limit(
                    valid_los if len(valid_los) >= 2 else los_arr, self.confidence
                )
            return self

        if self.control_limit_ is not None and score <= self.control_limit_:
            self._window.append(x)
            self._window_los.append(score)
            self.control_limit_ = _calculate_control_limit(
                self._window_los.to_array(), self.confidence
            )

        return self

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> ABSAD:
        """Updates the detector with the next instance.

        During warm-up, instances are accepted unconditionally into the window. Once the window
        is full, an instance is accepted only if its Local Outlier Score (LOS) is within the
        statistical control limit. Anomalous instances exceeding the control limit are rejected.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int or None): Ignored (unsupervised detector).

        Returns:
            ABSAD: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            if not _kernels._verify_active:
                return self
        x = np.asarray(X, dtype=np.float64)
        score = self.score_partial(x) if len(self._window) >= max(2, self.num_references) else 0.0
        self._update_with_score(x, score)
        return self

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores the next instance and then updates the model with it.

        This is prequential evaluation (test-then-train): the instance is scored with the model
        built from earlier instances, and then learned from. The instance is scored exactly once
        per step, avoiding the duplicate scoring of ``score_partial`` followed by ``fit_partial``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit and score.
            y (int or None): Ignored (unsupervised detector).

        Raises:
            ValueError: If `X` holds NaN.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        x = np.asarray(X, dtype=np.float64)
        score = self.score_partial(x)
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(x))
        self._update_with_score(x, score)
        return score

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance without modifying model state.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: Local Outlier Score (LOS). Higher scores indicate greater anomalousness.
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
            if not _kernels._verify_active:
                return s_rs
        else:
            s_rs = None

        if len(self._window) < max(2, self.num_references):
            s_py = 0.0
        else:
            x = np.asarray(X, dtype=np.float64)
            W = self._window.to_array()

            W_norm, x_norm = _normalize_window_and_point(W, x)
            ref_set, _ = _select_reference_set(
                W_norm, x_norm, self.num_neighbors, self.num_references
            )
            _, subspace = _calculate_feature_relevance(ref_set, x_norm, self.theta)

            s_py = _calculate_local_outlier_score(ref_set, x_norm, subspace)

        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-8, f"ABSAD verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels._verify_active
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            if y is not None and len(X) != len(y):
                raise ValueError("X and y must have the same length.")
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)
