from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.special import rel_entr

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _finite_float, _int_at_least, check_univariate


class RelativeEntropy(BaseModel):
    """Flags windows of a univariate stream whose value histogram does not match the frequent learned distributions, with a relative entropy test :cite:`wang2011statistical`.

    The model uses the multinomial goodness-of-fit test with multiple null hypotheses (Figure 1 of the paper), as evaluated in NAB :cite:`ahmad2017unsupervised`. The implementation is based on `NAB-relative_entropy <https://github.com/numenta/NAB/blob/master/nab/detectors/relative_entropy/relative_entropy_detector.py>`_. This model is univariate: each instance must hold exactly one value, and an instance with more raises `ValueError`. By default (`step=1`) windows slide one value at a time, as in NAB, so every value from the `window_size`-th on is tested against the hypotheses. Pass `step=window_size` (or `step=None`, which resolves to it) for the paper's non-overlapping windows, where each value belongs to exactly one tested window. Each tested window's score goes to the value that closes it and every other value scores 0.0 (NAB tests a window at every value, and the paper flags windows rather than values), so with `step=window_size` only one value in every `window_size` can score nonzero, and per-value metrics are not meaningful. For the same reason, `score` on held-out values after `fit` scores each of them as the value following the fitted ones and, with `step > 1`, returns 0.0 unless that value would close a window (with `step=window_size`, unless the number of fitted values is one short of a multiple of `window_size`); the default `step=1` is the setting for fitting and scoring separately. Unlike NAB, whose histogram puts the top two quantization levels in one bin, this implementation gives each of the `num_bins` equal-width buckets its own bin, as in the paper (Fig. 1, steps 3-4b), so its scores differ from NAB's. It follows NAB in scoring the first window 0.0, a case the paper is silent on. Following NAB, the anomaly score is 0.0 or 1.0: a window's histogram is compared against the learned hypotheses, and the score is 1.0 when the window agrees with no hypothesis, which is then added as a new hypothesis, or when the hypothesis it agrees with was created or agreed with by fewer than `c_th` earlier windows (Fig. 1, step 4e), and 0.0 otherwise. A new state is thus flagged in its first `c_th` windows and scores 0.0 from then on; the first hypothesis gets no exemption, so with `c_th > 1` the `c_th - 1` windows after the first one that agree with it are flagged as well. With the default `c_th=1`, as in NAB, a window that agrees with an existing hypothesis always scores 0.0, since a hypothesis's count starts at 1 and is incremented before the comparison.

    Args:
        min_val (float): Minimum value of the univariate stream. Values below this are clipped to it. Must be a finite real number (a NumPy number is accepted, but not a bool) and at most `max_val`: `TypeError` is raised for other types and `ValueError` for NaN, infinity or a value above `max_val`.
        max_val (float): Maximum value of the univariate stream. Values above this are clipped to it. Must be a finite real number (a NumPy number is accepted, but not a bool) and at least `min_val`: `TypeError` is raised for other types and `ValueError` for NaN, infinity or a value below `min_val`. If it equals `min_val`, the buckets have no width and every value scores 0.0, as NAB does for a constant data file.
        num_bins (int): Number of equal-width buckets between `min_val` and `max_val` that the values are quantized into. Must be an int >= 2 (a NumPy integer is accepted, but not a bool), since the test threshold `T` comes from the chi-squared distribution with `num_bins - 1` degrees of freedom: `TypeError` is raised for other types and `ValueError` for values below 2 (Default=5).
        window_size (int): The size of the window. Must be an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1 (Default=52).
        step (int or None): Number of values between the ends of consecutive tested windows. `1` gives NAB's sliding windows, which move by one value at a time; `window_size` (or `None`, which resolves to it) gives the paper's non-overlapping windows. Only the value that closes a tested window can score nonzero, so the default is the setting for per-value scores and for fitting and scoring separately. Must be `None` or an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1 (Default=1).
        c_th (int): The paper's rarity threshold. A window that agrees with a hypothesis scores 1.0 if fewer than `c_th` earlier windows created or agreed with that hypothesis, so a new state keeps being flagged until it has recurred. The default `1`, as in NAB, never flags a window that agrees with a hypothesis. Counts go up once per tested window, so with the default `step=1` they count values rather than the paper's non-overlapping windows. Must be an int >= 1 (a NumPy integer is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for values below 1 (Default=1).
        alpha (float): Significance level of the goodness-of-fit test. The threshold `T` is the `1 - alpha` quantile of the chi-squared distribution with `num_bins - 1` degrees of freedom, and a window agrees with a hypothesis when its test statistic is below `T`. The paper sets `T` at 0.95 or 0.99, i.e. `alpha=0.05` or `alpha=0.01` (the default, as in NAB). A larger `alpha` lowers `T`, so smaller changes in the distribution of the values are flagged. Treat it as a sensitivity setting rather than a false alarm rate: each hypothesis is learned from a single window, so a window drawn from the same distribution disagrees with it far more often than `alpha`. Must be a finite real number strictly between 0 and 1 (a NumPy number is accepted, but not a bool): `TypeError` is raised for other types and `ValueError` for other values (Default=0.01).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import RelativeEntropy
        >>> model = RelativeEntropy(min_val=0.0, max_val=1.0, window_size=5)
        >>> _ = model.fit_score(np.full((5, 1), 0.2))
        >>> model.score_partial(np.array([0.9])) > model.score_partial(np.array([0.2]))
        True
    """

    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "decision"

    def __init__(
        self,
        min_val: float,
        max_val: float,
        num_bins: int = 5,
        window_size: int = 52,
        step: int | None = 1,
        c_th: int = 1,
        alpha: float = 0.01,
    ) -> None:
        min_val = _finite_float(min_val, "min_val")
        max_val = _finite_float(max_val, "max_val")
        if min_val > max_val:
            raise ValueError(
                f"min_val must not exceed max_val, got min_val={min_val} and max_val={max_val}."
            )
        num_bins = _int_at_least(num_bins, "num_bins", 2)
        window_size = _int_at_least(window_size, "window_size", 1)
        if step is not None:
            step = _int_at_least(step, "step", 1, expected="None or an int")
        c_th = _int_at_least(c_th, "c_th", 1)
        alpha = _finite_float(alpha, "alpha")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}.")

        # Stored as Python floats even when given as ints or NumPy numbers
        self.min_val = min_val
        self.max_val = max_val

        # The last `window_size` values of the metric on which anomaly needs to be detected: the
        # values of the current window, which are the only ones the model reads
        self._py_util: deque[float] = deque(maxlen=window_size)

        # Number of values fitted so far, i.e. the position in the stream of the last value in util
        self._py_num_fitted = 0

        # Number of bins into which util is to be quantized, stored as a Python int even when
        # given as a NumPy integer
        self.N_bins = num_bins

        # Window size, stored as a Python int even when given as a NumPy integer
        self.W = window_size

        # Number of values between the ends of consecutive tested windows. step=1 (default) gives
        # NAB's sliding windows; None resolves to W (the paper's non-overlapping windows).
        self.step = self.W if step is None else step

        # Significance level of the goodness-of-fit test, stored as a Python float
        self.alpha = alpha

        # Threshold against which the test statistic is compared. It is set to
        # the point in the chi-squared cdf with N-bins -1 degrees of freedom that
        # corresponds to 1 - alpha (0.99 by default, as in NAB).
        self.T = stats.chi2.isf(self.alpha, self.N_bins - 1)

        # Tracks the current number of null hypothesis
        self._py_m = 0

        # Width of each quantization bucket (unrelated to `step`)
        self.stepSize = (max_val - min_val) / self.N_bins

        # Rows are the empirical frequencies of the learned hypotheses. Grows by one row
        # whenever a new hypothesis is added.
        self._py_P: NDArray[np.float64] = np.empty((0, self.N_bins))

        # List where c[i] tracks the number of windows that agree with P[i]
        self._py_c: list[int] = []

        # Rarity threshold (Fig. 1, step 4e): a window that agrees with P[i] is anomalous unless
        # c[i], counting that window, exceeds c_th. Counts start at 1, so c_th = 1 (the default,
        # as in NAB) never flags a window that agrees with a hypothesis.
        self.c_th = c_th

        self._rust_engine = (
            _kernels.RelativeEntropyEngine(
                min_val=float(self.min_val),
                max_val=float(self.max_val),
                num_bins=int(self.N_bins),
                window_size=int(self.W),
                step=int(self.step),
                c_th=int(self.c_th),
                alpha=float(self.alpha),
            )
            if _kernels.should_use_rust(None, _kernels.RelativeEntropyEngine)
            else None
        )

    @property
    def util(self) -> deque[float]:
        if self._rust_engine is not None and not _kernels._verify_active:
            return deque(self._rust_engine.util(), maxlen=self.W)
        return self._py_util

    @util.setter
    def util(self, value: deque[float]) -> None:
        self._py_util = value

    @property
    def num_fitted(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.num_fitted)
        return self._py_num_fitted

    @num_fitted.setter
    def num_fitted(self, value: int) -> None:
        self._py_num_fitted = int(value)

    @property
    def m(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.m)
        return self._py_m

    @m.setter
    def m(self, value: int) -> None:
        self._py_m = int(value)

    @property
    def P(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            m_val = int(self._rust_engine.m)
            arr: NDArray[np.float64] = np.asarray(
                self._rust_engine.hypotheses(), dtype=np.float64
            ).reshape(m_val, self.N_bins)
            return arr
        return self._py_P

    @P.setter
    def P(self, value: NDArray[np.float64]) -> None:
        self._py_P = value

    @property
    def c(self) -> list[int]:
        if self._rust_engine is not None and not _kernels._verify_active:
            return list(self._rust_engine.counts())
        return self._py_c

    @c.setter
    def c(self, value: list[int]) -> None:
        self._py_c = value

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> RelativeEntropy:
        """Updates the model with the next instance. It appends `X` to the window buffer, which keeps only the last `window_size` values, and, when `X` closes a window (the window is full and ends `step` values after the previous tested window, counting from the first full window), either learns it as the first hypothesis or updates the agreeing hypothesis's count, adding it as a new hypothesis otherwise. Values that don't close a window are only appended to the window buffer; the learned hypotheses and counts are unchanged.

        Args:
            X (float or np.float64 array): The instance to fit, holding exactly one value.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.

        Raises:
            ValueError: If `X` holds more than one value or is NaN. The model is left unchanged.
        """
        x = self._value(X)
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(x)
            if not _kernels._verify_active:
                return self
        return self._fit_scalar_py(x)

    def _fit_scalar_py(self, x: float) -> RelativeEntropy:
        self._py_util.append(x)
        self._py_num_fitted += 1

        if self.stepSize != 0.0 and self._closes_window(self._py_num_fitted):
            P_hat, index = self._window_index(self._py_util)
            self._fit_window(P_hat, index)

        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the window ending with the given instance, i.e., the last `W - 1` fitted values followed by `X`, if `X` would close a window. This method does not change the model, so `score` after `fit` scores every row as the value following the fitted ones: with the default `step=1` that value always closes a window, whereas with `step=window_size` it returns all 0.0 unless the number of fitted values is one short of a multiple of `window_size`.

        Args:
            X (float or np.float64 array): The instance to score, holding exactly one value.

        Returns:
            float: Decision score: ``1.0`` if the window agrees with no hypothesis, or with one that
                fewer than ``c_th`` earlier windows created or agreed with (never, at the default
                ``c_th=1``), and ``0.0`` if it agrees with another hypothesis. Also ``0.0``
                before the window is full, when ``X`` doesn't close a window (per ``step``, only
                the value that closes a window gets its score), before any hypothesis has been
                learned, or when ``min_val == max_val`` (bucket width ``stepSize`` is 0).
                Higher scores indicate more anomalous windows (agreeing with fewer hypotheses).
        """
        x = self._value(X)
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(x))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_scalar_py(x)
            assert s_rs == s_py, f"RelativeEntropy verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return self._score_scalar_py(x)

    def _score_scalar_py(self, x: float) -> float:
        if (
            self.stepSize == 0.0
            or not self._closes_window(self._py_num_fitted + 1)
            or self._py_m == 0
        ):
            return 0.0

        start = max(0, len(self._py_util) - self.W + 1)
        window = list(self._py_util)[start:] + [x]

        _, index = self._window_index(window)

        return self._score_window(index)

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        """Scores the window ending with the given instance and then fits the model to it, as NAB's detector does for each record. Only a value that closes a window (per `step`) gets that window's score and has the window fitted; any other value scores 0.0 and is only appended to the window buffer.

        Args:
            X (float or np.float64 array): The instance to fit and score, holding exactly one value.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            float: The anomalousness score of the input instance, as in `score_partial`.

        Raises:
            ValueError: If `X` holds more than one value or is NaN. The model is left unchanged.
        """
        x = self._value(X)
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(x))

        self._py_util.append(x)
        self._py_num_fitted += 1

        if self.stepSize == 0.0 or not self._closes_window(self._py_num_fitted):
            if self._rust_engine is not None:
                s_rs = float(self._rust_engine.fit_score_scalar(x))
                assert s_rs == 0.0
            return 0.0

        # Computed once and shared: the score reads `index` before `_fit_window` changes
        # `self.P`/`self.c`/`self.m`, matching the score-then-fit order of `score_partial`
        # followed by `fit_partial`.
        P_hat, index = self._window_index(self._py_util)
        score = 0.0 if self._py_m == 0 else self._score_window(index)
        self._fit_window(P_hat, index)
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.fit_score_scalar(x))
            assert s_rs == score, f"RelativeEntropy verify mismatch: {s_rs} vs {score}"

        return score

    def fit(self, X: Any, y: Any = None) -> RelativeEntropy:
        """Fits a univariate batch of instances in order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            self._rust_engine.fit_batch(np.asarray(arr, dtype=np.float64))
            return self
        super().fit(X, y)
        return self

    def score(self, X: Any) -> NDArray[np.float64]:
        """Scores a univariate batch of instances without mutating state."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, expected_cols=1))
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
        """Scores and fits a univariate batch of instances in prequential order."""
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y, expected_cols=1))
            is not None
        ):
            if arr.dtype == np.float32:
                return np.asarray(self._rust_engine.fit_score_batch_f32(arr), dtype=np.float64)
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)

    @staticmethod
    def _value(X: NDArray[Any]) -> float:
        return check_univariate(X, "RelativeEntropy", reject_nan=True)

    def _closes_window(self, position: int) -> bool:
        """Whether the value at `position` in the stream closes a tested window: the window must
        be full and its end must land `step` values past the end of the previous tested window,
        counting from the first full window. With the default `step == 1` this is true for every
        value from the first full window on (NAB's sliding windows); with `step == W` it is true
        once per `W` values (the paper's non-overlapping windows).

        Args:
            position (int): The number of values fitted counting the value that would close the
                window, i.e. `num_fitted` in `fit_partial`/`fit_score_partial`, or
                `num_fitted + 1` for the hypothetical window in `score_partial`.

        Returns:
            bool: True if the window ending at `position` should be fitted/scored.
        """
        return position >= self.W and (position - self.W) % self.step == 0

    def _window_index(self, window: Sequence[float]) -> tuple[NDArray[Any], int]:
        """Computes a window's empirical histogram and the index of the hypothesis it agrees with.

        Args:
            window (sequence of float): The values in the window, in order.

        Returns:
            tuple: `(P_hat, index)`, where `P_hat` is the np.float64 array of shape `(N_bins,)`
                returned by `_histogram` and `index` is the return value of
                `_get_agreement_hypothesis(P_hat)`.
        """
        P_hat = self._histogram(window)
        index = self._get_agreement_hypothesis(P_hat)

        return P_hat, index

    def _score_window(self, index: int) -> float:
        """Scores a window from the index of the hypothesis it agrees with.

        Args:
            index (int): The return value of `_get_agreement_hypothesis` for the window.

        Returns:
            float: 1.0 if the window agrees with no hypothesis, or with one that fewer than `c_th` earlier windows created or agreed with (Fig. 1, step 4e), and 0.0 otherwise.
        """
        if index == -1:
            return 1.0

        # Fig. 1 increments c_i and then calls the window non-anomalous if c_i > c_th; the score
        # is read before `_fit_window` increments, hence the + 1.
        return 1.0 if self._py_c[index] + 1 <= self.c_th else 0.0

    def _fit_window(self, P_hat: NDArray[Any], index: int) -> None:
        """Fits a window from its histogram and the index of the hypothesis it agrees with: updates
        the agreeing hypothesis's count, or adds `P_hat` as a new hypothesis if none agrees.

        Args:
            P_hat (np.float64 array of shape (N_bins,)): The empirical frequencies of the window,
                used only when a new hypothesis needs to be added.
            index (int): The return value of `_get_agreement_hypothesis` for the window.
        """
        if index != -1:
            self._py_c[index] += 1
        else:
            self._add_hypothesis(P_hat)

    def _add_hypothesis(self, P_hat: NDArray[Any]) -> None:
        """Learns `P_hat` as a new hypothesis with a window count of 1.

        Args:
            P_hat (np.float64 array of shape (N_bins,)): The empirical frequencies of the window.
        """
        self._py_P = np.vstack([self._py_P, P_hat])
        self._py_c.append(1)
        self._py_m += 1

    def _histogram(self, window: Sequence[float]) -> NDArray[Any]:
        """Computes the empirical frequency histogram `P_hat` of a window.

        Args:
            window (sequence of float): The values in the window, in order.

        Returns:
            np.float64 array of shape (N_bins,): The empirical frequencies of the quantized window.
        """
        values = np.clip(np.asarray(window, dtype=np.float64), self.min_val, self.max_val)
        # Levels 1 to N_bins map to bins 0 to N_bins - 1, one bucket per level, as in the
        # paper's quantizer (Fig. 1, steps 3-4b). Clipping the level to [1, N_bins] puts
        # min_val in the first bucket (ceil((min_val - min_val) / stepSize) == 0 otherwise)
        # and also absorbs the floating-point round-off that can put a value already clipped
        # to max_val one level past N_bins (e.g. ceil((100-0)/(100/29)) == 30).
        B_current = np.clip(
            np.ceil((values - self.min_val) / self.stepSize), 1, self.N_bins
        ).astype(int)

        return np.bincount(B_current - 1, minlength=self.N_bins) / len(window)

    def _get_agreement_hypothesis(self, P_hat: NDArray[Any]) -> int:
        """This function computes multinomial goodness-of-fit test. It calculates
        the relative entropy test statistic between P_hat and all `m` null
        hypotheses and compares it against the threshold `T` based on cdf of
        chi-squared distribution. The test relies on the observation that if the
        null hypothesis P is true, then as the number of samples grow the relative
        entropy converges to a chi-squared distribution1 with K-1 degrees of
        freedom.
        The function returns the index of hypothesis that agrees with minimum
        relative entropy. If all hypotheses disagree, the function returns -1.
        @param P_hat    (np.float64 array of shape (N_bins,))  Empirical frequencies of the current window.
        @return index   (int)   Index of the hypothesis with the minimum test
                                statistic.
        """
        if self._py_m == 0:
            return -1

        # Keep stats.entropy's normalization without its general input handling.
        p = P_hat / P_hat.sum()
        q = self._py_P / self._py_P.sum(axis=1, keepdims=True)
        entropies = 2 * self.W * rel_entr(p, q).sum(axis=1)
        index = int(entropies.argmin())
        return index if entropies[index] < self.T else -1
