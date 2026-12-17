from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.utils.validation import _int_at_least, check_univariate

# The amplitude below which a frequency counts as absent, and the smallest local average that a score divides by.
EPS = 1e-8


class SpectralResidual(BaseModel):
    """Scores each value of a univariate stream with the Spectral Residual (SR) saliency of the value in a sliding window :cite:`ren2019time`.

    For each value ``x_n``, the model takes the window of the last ``window_size`` values, which ends with ``x_n``, and appends ``num_estimated_points`` copies of the estimated value ``x_{n+1} = x_{n-m+1} + g m``. The gradient ``g`` is the average slope of the lines from ``x_{n-i}`` to ``x_n`` for ``i = 1, ..., m``. SR then transforms the extended window ``x``:

    1. The Fourier transform of ``x`` gives the log amplitude spectrum ``L(f)`` and the phase spectrum ``P(f)``.
    2. The spectral residual is ``R(f) = L(f) - AL(f)``, where ``AL(f)`` is the average of ``L`` over ``filter_size`` frequencies.
    3. The inverse Fourier transform gives the saliency map ``S(x) = |F^{-1}(exp(R(f) + i P(f)))|``.

    The score of ``x_n`` is ``(S(x_n) - S_bar) / S_bar``, where ``S_bar`` is the average saliency of the ``num_average_points`` values before ``x_n``. Higher scores are more anomalous. The paper labels a value as an anomaly if its score is above a threshold ``tau = 3``. The model returns the score itself, so you can apply the threshold to the scores. The score is 0.0 for the first ``window_size - 1`` values, until the window is full.

    Only the SR part of the paper is implemented. SR-CNN, which trains a convolutional network on the saliency map, is not.

    Section 4.1 explicitly describes the online sliding window and the estimated points in Eqs. (8) and (9). Each score uses only fitted values and the candidate value, with no future observations. Memory is bounded by the window and extension sizes, and scoring costs ``O(N log N)`` for ``N = window_size + num_estimated_points``, independent of stream length.

    The implementation differs from the paper as follows. The authors' code at https://github.com/microsoft/anomalydetector settles the details that the paper leaves open:

    - The paper writes the average filter ``h_q`` as a ``q x q`` matrix for images. As in the authors' code, ``AL(f)`` is the trailing average of the last ``filter_size`` log amplitudes, over fewer amplitudes for the first frequencies.
    - The paper does not say what happens at a zero amplitude, where the log is undefined. As in the authors' code, a frequency with an amplitude of at most ``1e-8`` gets the log amplitude 0 and does not contribute to the saliency map.
    - The model divides by ``max(S_bar, 1e-8)``, so that the score stays finite on a constant series.

    The reference comparison uses revision ``a3260ea0ddfb868986b924a245e003a97143f9df`` of the authors' repository. Its source files carry a restrictive Microsoft license header despite the repository's MIT license; they were used only for comparison. Applying Eq. (7) to the reference saliency on the same paper-extended windows matches this model to within 1e-14 in the regression fixture. The model differs from the authors' code where the code differs from the paper:

    - The code computes the estimated value from the 6 values before ``x_n``, so that ``x_n`` does not enter the gradient. The model follows Eqs. (8) and (9), whose gradient ends at ``x_n``. A spike at ``x_n`` then also raises the estimated values, which can lower its saliency.
    - The code scores ``|S(x_n) - S_avg| / S_avg / 10``, clipped to ``[0, 1]``, where ``S_avg`` is the average saliency of the last 40 values including ``x_n``. The model uses the score of Eq. (7) with ``z = 21``, as in the paper.
    - The code splits a series into batches and scores each batch in one window. The model scores each value in the window that ends with it, as in the streaming setting of the paper.

    Args:
        window_size (int): The sliding window size ``omega``, the number of real values in each window. Must be greater than ``num_gradient_points`` and ``num_average_points``. The paper uses 1440 on KPI, 64 on Yahoo and 30 on the Microsoft data (Default=64).
        filter_size (int): The width ``q`` of the average filter on the log amplitude spectrum (Default=3).
        num_average_points (int): The number ``z`` of preceding saliency values that ``S_bar`` averages (Default=21).
        num_estimated_points (int): The number ``kappa`` of estimated points that the model appends after ``x_n`` (Default=5).
        num_gradient_points (int): The number ``m`` of preceding values that the gradient of the estimated point uses (Default=5).

    Raises:
        ValueError: If a parameter is less than 1, or ``window_size`` is not greater than ``num_gradient_points`` and ``num_average_points``.

    Examples:
        >>> import numpy as np
        >>> from pysad.models import SpectralResidual
        >>> rng = np.random.default_rng(0)
        >>> model = SpectralResidual(window_size=32, num_average_points=8, num_gradient_points=4)
        >>> _ = model.fit_score(rng.normal(0.0, 0.1, size=(32, 1)))
        >>> model.score_partial(np.array([5.0])) > model.score_partial(np.array([0.0]))
        True
    """

    def __init__(
        self,
        window_size: int = 64,
        filter_size: int = 3,
        num_average_points: int = 21,
        num_estimated_points: int = 5,
        num_gradient_points: int = 5,
    ) -> None:
        self.filter_size = _int_at_least(filter_size, "filter_size", 1)
        self.num_average_points = _int_at_least(num_average_points, "num_average_points", 1)
        self.num_estimated_points = _int_at_least(num_estimated_points, "num_estimated_points", 1)
        self.num_gradient_points = _int_at_least(num_gradient_points, "num_gradient_points", 1)
        self.window_size = _int_at_least(
            value=window_size,
            name="window_size",
            minimum=max(self.num_gradient_points, self.num_average_points) + 1,
        )
        # Each window ends with the scored value, so the model keeps the window_size - 1 values before it.
        self._py_values: NDArray[np.float64] = np.zeros(self.window_size - 1)
        self._py_num_values = 0
        self._rust_engine = (
            _kernels.SpectralResidualEngine(
                window_size=int(self.window_size),
                filter_size=int(self.filter_size),
                num_average_points=int(self.num_average_points),
                num_estimated_points=int(self.num_estimated_points),
                num_gradient_points=int(self.num_gradient_points),
            )
            if _kernels.should_use_rust(None, _kernels.SpectralResidualEngine)
            else None
        )

    @property
    def values_(self) -> NDArray[np.float64]:
        if self._rust_engine is not None and not _kernels._verify_active:
            arr: NDArray[np.float64] = np.asarray(self._rust_engine.values(), dtype=np.float64)
            return arr
        return self._py_values

    @values_.setter
    def values_(self, value: NDArray[np.float64]) -> None:
        self._py_values = value

    @property
    def num_values_(self) -> int:
        if self._rust_engine is not None and not _kernels._verify_active:
            return int(self._rust_engine.num_values)
        return self._py_num_values

    @num_values_.setter
    def num_values_(self, value: int) -> None:
        self._py_num_values = int(value)

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> SpectralResidual:
        """Appends the next value to the window and drops the oldest value once the window is full.

        Args:
            X (float or np.float64 array): The instance to fit, holding exactly one value (e.g. a scalar or an array of shape (1,)).
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: The model itself.

        Raises:
            ValueError: If `X` does not hold exactly one value.
        """
        value = check_univariate(X, "SpectralResidual")
        if self._rust_engine is not None:
            self._rust_engine.fit_scalar(value)
            if not _kernels._verify_active:
                return self

        if self._py_num_values < self._py_values.size:
            self._py_values[self._py_num_values] = value
            self._py_num_values += 1
        else:
            self._py_values[:-1] = self._py_values[1:]
            self._py_values[-1] = value

        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores `X` by its saliency in the window of the last ``window_size - 1`` fitted values followed by `X`. This method does not change the model.

        Args:
            X (float or np.float64 array): The instance to score, holding exactly one value (e.g. a scalar or an array of shape (1,)). Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The relative difference between the saliency of `X` and the average saliency of the preceding values, or 0.0 until the window is full.

        Raises:
            ValueError: If `X` does not hold exactly one value.
        """
        value = check_univariate(X, "SpectralResidual")
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_scalar(value))
            if not _kernels._verify_active:
                return s_rs
            s_py = self._score_scalar_py(value)
            assert np.isclose(s_rs, s_py, rtol=1e-7, atol=1e-8), (
                f"SpectralResidual verify mismatch: {s_rs} vs {s_py}"
            )
            return s_rs
        return self._score_scalar_py(value)

    def _score_scalar_py(self, value: float) -> float:
        if self._py_num_values < self._py_values.size:
            return 0.0

        n = self.window_size
        m = self.num_gradient_points
        x = np.empty(n + self.num_estimated_points)
        x[: n - 1] = self._py_values
        x[n - 1] = value
        # Eqs. (8) and (9): x_{n+1} = x_{n-m+1} + m * mean_i (x_n - x_{n-i}) / i.
        gradient = ((value - x[n - 1 - m : n - 1][::-1]) / np.arange(1, m + 1)).mean()
        x[n:] = x[n - m] + m * gradient

        spectrum = np.fft.fft(x)
        amplitude = np.abs(spectrum)
        present = amplitude > EPS
        log_amplitude = np.log(amplitude, out=np.zeros_like(amplitude), where=present)
        # The trailing average over the last filter_size log amplitudes, over fewer at the start.
        sums = log_amplitude.cumsum()
        sums[self.filter_size :] -= sums[: -self.filter_size].copy()
        average = sums / np.minimum(np.arange(1, x.size + 1), self.filter_size)
        # exp(R(f) + i P(f)) = exp(L(f) - AL(f)) * spectrum / A(f).
        residual = np.divide(spectrum, amplitude, out=np.zeros_like(spectrum), where=present)
        residual *= np.exp(log_amplitude - average)
        saliency = np.abs(np.fft.ifft(residual))

        preceding = saliency[n - 1 - self.num_average_points : n - 1].mean()
        return float((saliency[n - 1] - preceding) / max(preceding, EPS))

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores and fits one value in prequential order."""
        value = check_univariate(X, "SpectralResidual")
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_scalar(value))
        score = self.score_partial(X)
        self.fit_partial(X, y)
        return score

    def fit(self, X: Any, y: Any = None) -> SpectralResidual:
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
