from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel, _has_nan
from pysad.models.stream_pipeline import _FUSABLE_DET_ENGINES
from pysad.statistics import PageHinkleyMeter


class DriftAdaptiveDetector(BaseModel):
    """Resets a detector when its scores trigger a drift alert.

    Uses the external change-monitoring approach of Bifet and Gavaldà
    :cite:`bifet2007learning`, with Page's cumulative statistic
    :cite:`page1954continuous`. This class composes existing detectors and meters.
    It does not define a new anomaly detection algorithm.

    Each update scores the instance, updates the meter, and then fits the instance.
    If the meter signals drift, the wrapper first creates a fresh detector and meter.
    The new detector learns the alerting instance once. The returned score comes
    from the old detector. ``score_partial`` changes neither detector nor meter.

    Differences from the papers: the wrapper monitors anomaly scores rather than
    classification errors. ``score_transform`` can map scores to bounded indicators.
    Page-Hinkley alerts when its two-sided statistic exceeds ``threshold``.
    Unlike the ADWIN paper's window-based retraining, resets retain no old instances.
    The meter also starts fresh because the new detector changes the score stream.
    Unlike River's default Page-Hinkley monitor, it adds no warmup or exponential decay.
    Non-finite transformed scores do not update the meter, but the detector still learns.

    Memory and update cost follow the detector. The Page-Hinkley monitor adds
    constant memory and update cost. The wrapper stores no stream history.
    Factories must return fresh detectors.
    For reproducible resets, use a factory with a fixed ``random_state``.
    For pickle support, use a top-level callable or ``functools.partial``.

    Args:
        model_factory (callable): A zero-argument callable that creates a fresh detector.
        drift_meter (PageHinkleyMeter or None): An unfitted Page-Hinkley meter to copy.
            None selects PageHinkleyMeter (Default=None).
        threshold (float): Positive Page-Hinkley alarm threshold (Default=50.0).
        score_transform (callable or None): Maps a score to the drift-monitoring value.
            None uses the score directly. Output scores always stay unchanged (Default=None).

    Raises:
        TypeError: If ``drift_meter`` is not a PageHinkleyMeter or None.

    Attributes:
        model_ (BaseModel): The current detector.
        drift_meter_ (PageHinkleyMeter): The current drift monitor.
        drift_detected_ (bool): Whether the last fit reset the detector.
        num_resets_ (int): The number of drift resets.
    """

    _is_detector: ClassVar[bool] = False

    def __init__(
        self,
        model_factory: Callable[[], BaseModel],
        drift_meter: PageHinkleyMeter | None = None,
        threshold: float = 50.0,
        score_transform: Callable[[float], float] | None = None,
    ) -> None:
        if drift_meter is not None and not isinstance(drift_meter, PageHinkleyMeter):
            raise TypeError("drift_meter must be a PageHinkleyMeter or None.")
        if threshold <= 0.0:
            raise ValueError("threshold must be positive.")
        self.model_factory = model_factory
        self.drift_meter = deepcopy(drift_meter) if drift_meter is not None else PageHinkleyMeter()
        self.threshold = threshold
        self.score_transform = score_transform
        self.model_ = model_factory()
        self.drift_meter_ = deepcopy(self.drift_meter)
        self.drift_detected_ = False
        self.num_resets_ = 0

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> DriftAdaptiveDetector:
        """Updates the drift monitor and fits the instance after any reset.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to learn.
            y (int or None): The label to pass to the detector (Default=None).

        Returns:
            DriftAdaptiveDetector: The wrapper itself.
        """
        self.fit_score_partial(X, y)
        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Returns the detector's score without learning or updating the meter.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: The anomaly score. Higher values mean more anomalous instances.
        """
        return self.model_.score_partial(X)

    @property
    def output_kind(self) -> Literal["score", "probability", "decision"]:
        """Output kind produced by the wrapped detector."""
        return self.model_.output_kind

    def _can_predict(self) -> bool:
        return self.model_._can_predict()

    def _decide_from_score(self, score: float) -> int:
        return self.model_._decide_from_score(score)

    def _update_after_score(self, score: float, X: NDArray[np.float64], y: int | None) -> None:
        value = score if self.score_transform is None else self.score_transform(score)
        self.drift_detected_ = False
        if math.isfinite(value):
            self.drift_meter_.update(value)
            self.drift_detected_ = self.drift_meter_.get() > self.threshold
        if self.drift_detected_:
            self.model_ = self.model_factory()
            self.drift_meter_ = deepcopy(self.drift_meter)
            self.num_resets_ += 1
        self.model_.fit_partial(X, y)

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        """Scores the instance before updating the meter and detector.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and learn.
            y (int or None): The label to pass to the detector (Default=None).

        Returns:
            float: The score before learning or resetting.
        """
        score = self.model_.score_partial(X)
        self._update_after_score(score, X, y)
        return score

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        if (
            not _kernels.is_verify_mode()
            and _kernels.fused_drift_adaptive_run_segment is not None
            and self.score_transform is None
            and getattr(self.drift_meter_, "_rust_engine", None) is not None
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
            and y is None
        ):
            n = len(X)
            if n == 0:
                return np.empty(0, dtype=np.float64)
            arr = np.asarray(X, dtype=np.float64)
            chunks: list[NDArray[np.float64]] = []
            pos = 0
            while pos < n:
                det_eng = getattr(self.model_, "_rust_engine", None)
                ph_eng = getattr(self.drift_meter_, "_rust_engine", None)
                if (
                    det_eng is None
                    or ph_eng is None
                    or not isinstance(det_eng, _FUSABLE_DET_ENGINES)
                ):
                    tail = super().fit_score(arr[pos:], None)
                    chunks.append(np.asarray(tail, dtype=np.float64))
                    break
                _kernels.sync_rust_rng(self.model_, det_eng)
                seg_scores, stop_idx, drifted = _kernels.fused_drift_adaptive_run_segment(
                    det_eng, ph_eng, arr, pos, float(self.threshold)
                )
                chunks.append(np.asarray(seg_scores, dtype=np.float64))
                sync_fn = getattr(self.model_, "_sync_from_rust", None)
                if callable(sync_fn):
                    sync_fn()
                if not drifted:
                    self.drift_detected_ = False
                    break
                self.drift_detected_ = True
                self.model_ = self.model_factory()
                self.drift_meter_ = deepcopy(self.drift_meter)
                self.num_resets_ += 1
                self.model_.fit_partial(arr[stop_idx], None)
                pos = stop_idx + 1
            return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return np.asarray(super().fit_score(X, y), dtype=np.float64)

    def predict_partial(self, X: NDArray[np.float64]) -> int:
        """Predicts a binary label using the wrapped detector without learning."""
        if not self._can_predict():
            self._decide_from_score(0.0)
        score = self.model_.score_partial(X)
        return self.model_._decide_from_score(score)

    def fit_predict_partial(self, X: NDArray[np.float64], y: int | None = None) -> int:
        """Predicts a binary label before updating the drift monitor and detector."""
        if not self._can_predict():
            self._decide_from_score(0.0)
        score = self.model_.score_partial(X)
        decision = self.model_._decide_from_score(score)
        self._update_after_score(score, X, y)
        return decision

    def score_explain_partial(self, X: NDArray[Any]) -> tuple[float, NDArray[np.float64]]:
        """Returns the score and feature attributions from ``model_`` without learning.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and explain.

        Returns:
            tuple: ``(score, attributions)`` from ``self.model_``.

        Raises:
            TypeError: If ``self.model_`` does not support ``explain_partial`` or
                ``score_explain_partial``.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        score_explain_fn = getattr(self.model_, "score_explain_partial", None)
        if score_explain_fn is not None:
            score, attr = score_explain_fn(X)
            return float(score), np.asarray(attr, dtype=np.float64)
        explain_fn = getattr(self.model_, "explain_partial", None)
        if explain_fn is not None:
            return float(self.model_.score_partial(X)), np.asarray(explain_fn(X), dtype=np.float64)
        raise TypeError(f"{type(self.model_).__name__} does not support explain_partial.")

    def explain_partial(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Returns per-feature attributions from ``model_`` without learning.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to explain.

        Returns:
            np.float64 array: Feature attributions from ``self.model_``.

        Raises:
            TypeError: If ``self.model_`` does not support ``explain_partial`` or
                ``score_explain_partial``.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        explain_fn = getattr(self.model_, "explain_partial", None)
        if explain_fn is not None:
            return np.asarray(explain_fn(X), dtype=np.float64)
        score_explain_fn = getattr(self.model_, "score_explain_partial", None)
        if score_explain_fn is not None:
            return np.asarray(score_explain_fn(X)[1], dtype=np.float64)
        raise TypeError(f"{type(self.model_).__name__} does not support explain_partial.")
