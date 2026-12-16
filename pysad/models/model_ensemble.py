from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel, _has_nan
from pysad.core.base_score_ensembler import BaseScoreEnsembler
from pysad.models.stream_pipeline import _FUSABLE_DET_ENGINES, StreamPipeline
from pysad.transform.ensemble import (
    AverageScoreEnsembler,
    MaximumScoreEnsembler,
    MedianScoreEnsembler,
)


def _uses_global_rng(obj: Any) -> bool:
    """Returns whether ``obj`` may draw from NumPy's global ``RandomState`` during streaming."""
    if isinstance(obj, ModelEnsemble):
        return any(_uses_global_rng(m) for m in obj.models) or _uses_global_rng(obj.ensembler)
    if isinstance(obj, StreamPipeline):
        return (
            any(_uses_global_rng(t) for t in obj.preprocessors)
            or _uses_global_rng(obj.model)
            or any(_uses_global_rng(p) for p in obj.postprocessors)
        )
    global_rng = np.random.mtrand._rand
    for val in vars(obj).values():
        if val is global_rng:
            return True
    return getattr(obj, "random_state", 0) is None and (
        "random_state" in inspect.signature(type(obj).__init__).parameters
    )


class ModelEnsemble(BaseModel):
    """Combines multiple streaming anomaly detectors (or pipelines) with a score ensembler.

    Each instance is passed to every model in ``models`` in order, and the resulting vector of
    anomaly scores is combined by ``ensembler`` (defaulting to :class:`~pysad.transform.ensemble.AverageScoreEnsembler`).
    Because raw detector scores have different scales, wrap each detector in a normalizing pipeline
    first—for example ``(LODA() | ZScorePostprocessor(200)) & (xStream() | ZScorePostprocessor(200))``.

    ``ModelEnsemble`` is itself a :class:`~pysad.core.BaseModel`, so it composes with preprocessors
    and calibrators via ``|`` and works directly with :func:`~pysad.evaluation.evaluate_stream`.

    Args:
        models (sequence of BaseModel): At least one detector or pipeline to ensemble, in order.
        ensembler (BaseScoreEnsembler or None): Score combiner applied to the vector of model scores. If None, uses :class:`~pysad.transform.ensemble.AverageScoreEnsembler` (Default=None).

    Raises:
        ValueError: If ``models`` is empty.
    """

    _is_detector: ClassVar[bool] = False

    def __init__(
        self,
        models: Sequence[BaseModel],
        ensembler: BaseScoreEnsembler | None = None,
    ) -> None:
        if len(models) == 0:
            raise ValueError("models must contain at least one model.")
        self.models = tuple(models)
        self._default_ensembler = ensembler is None
        self.ensembler: BaseScoreEnsembler = (
            AverageScoreEnsembler() if ensembler is None else ensembler
        )

    def _can_batch(self) -> bool:
        return sum(_uses_global_rng(c) for c in (*self.models, self.ensembler)) <= 1

    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> Self:
        """Updates every constituent model (and the ensembler if stateful) with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int or None): The label of the instance, passed to each model (Default=None).

        Returns:
            Self: The ensemble itself.
        """
        if self.ensembler._stateless:
            for model in self.models:
                model.fit_partial(X, y)
            return self

        scores = np.fromiter(
            (model.fit_score_partial(X, y) for model in self.models),
            dtype=np.float64,
            count=len(self.models),
        )
        self.ensembler.fit_partial(scores)
        return self

    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the next instance across all constituent models without mutating state.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score.

        Returns:
            float: Combined anomaly score. Higher scores represent more anomalous instances.
        """
        scores = np.fromiter(
            (model.score_partial(X) for model in self.models),
            dtype=np.float64,
            count=len(self.models),
        )
        return self.ensembler.transform_partial(scores)

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        """Fits and scores the next instance across all constituent models in prequential order.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit and score.
            y (int or None): The label of the instance, passed to each model (Default=None).

        Returns:
            float: Combined anomaly score.
        """
        scores = np.fromiter(
            (model.fit_score_partial(X, y) for model in self.models),
            dtype=np.float64,
            count=len(self.models),
        )
        return self.ensembler.fit_transform_partial(scores)

    def fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> Self:
        """Fits all constituent models (and the ensembler if stateful) to a batch of instances.

        An empty batch leaves the ensemble unchanged.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit, in order.
            y (np.int32 array of shape (num_instances,) or None): The labels of the instances, in order, passed to each model. Models that do not use labels ignore them (Default=None).

        Raises:
            ValueError: If any instance in ``X`` holds NaN, at the first instance that does.
            ValueError: If ``y`` is given and its length differs from that of ``X``.

        Returns:
            Self: The ensemble itself.
        """
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        if not self._can_batch():
            super().fit(X, y)
            return self
        if len(X) == 0:
            return self
        if self.ensembler._stateless:
            for model in self.models:
                model.fit(X, y)
            return self
        self.fit_score(X, y)
        return self

    def _fused_members_spec(self) -> list[Any] | None:
        if _kernels.fused_ensemble_fit_score_batch is None or _kernels.is_verify_mode():
            return None
        spec: list[Any] = []
        for m in self.models:
            if isinstance(m, StreamPipeline):
                eng = m._fused_engines()
                if eng is None:
                    return None
                spec.append(eng)
            else:
                det_eng = getattr(m, "_rust_engine", None)
                if det_eng is None or not isinstance(det_eng, _FUSABLE_DET_ENGINES):
                    return None
                spec.append(det_eng)
        return spec

    def _sync_rust_rngs_for_members(self) -> None:
        for m in self.models:
            target = m.model if isinstance(m, StreamPipeline) else m
            _kernels.sync_rust_rng(target, getattr(target, "_rust_engine", None))

    def _sync_members_from_rust(self) -> None:
        for m in self.models:
            if isinstance(m, StreamPipeline):
                m._sync_stages_from_rust()
            else:
                sync_fn = getattr(m, "_sync_from_rust", None)
                if callable(sync_fn):
                    sync_fn()

    def _ensemble_combine_args(self, n_detectors: int) -> tuple[str, list[float] | None]:
        ens = self.ensembler
        if isinstance(ens, AverageScoreEnsembler):
            if ens.estimator_weights is None:
                return "average", None
            weights = np.asarray(ens.estimator_weights, dtype=np.float64)
            if weights.shape not in ((n_detectors,), (1, n_detectors)):
                raise ValueError(
                    f"Bad input shape of estimator_weights: expected ({n_detectors},) or (1, {n_detectors}), "
                    f"got {weights.shape}."
                )
            w = weights.ravel()
            if not np.all(np.isfinite(w)):
                raise ValueError("AverageScoreEnsembler got non-finite estimator_weights.")
            if w.sum() == 0.0:
                raise ValueError("AverageScoreEnsembler got estimator_weights that sum to zero.")
            return "average", w.tolist()
        if isinstance(ens, MaximumScoreEnsembler):
            return "max", None
        if isinstance(ens, MedianScoreEnsembler):
            return "median", None
        return "matrix", None

    def score(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Scores a batch of instances across all constituent models without mutating state.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to score, in order. An empty batch produces an empty score array.

        Raises:
            ValueError: If any instance in ``X`` holds NaN, at the first instance that does.

        Returns:
            np.float64 array of shape (num_instances,): The combined anomaly scores of the instances in order.
        """
        X = maybe_arrow_to_numpy(X)
        if not self._can_batch():
            return super().score(X)
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        spec = self._fused_members_spec()
        if (
            spec is not None
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and bool(np.isfinite(X).all())
        ):
            mode, w_list = self._ensemble_combine_args(len(self.models))
            arr = np.asarray(X, dtype=np.float64)
            out = _kernels.fused_ensemble_score_batch(spec, arr, mode, w_list)
            if mode == "matrix":
                return np.asarray(self.ensembler.transform(out), dtype=np.float64)
            return np.asarray(out, dtype=np.float64)
        matrix = np.column_stack([model.score(X) for model in self.models])
        return np.asarray(self.ensembler.transform(matrix), dtype=np.float64)

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.float64]:
        """Fits and scores a batch of instances across all constituent models in prequential order.

        Each constituent model scores each instance before it learns from that instance. A stateful ensembler learns from each score before it combines that score. This order is prequential evaluation, also called test-then-train. An empty batch produces an empty score array.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit and score, in order.
            y (np.int32 array of shape (num_instances,) or None): The labels of the instances, in order, passed to each model. Models that do not use labels ignore them (Default=None).

        Raises:
            ValueError: If any instance in ``X`` holds NaN, at the first instance that does.
            ValueError: If ``y`` is given and its length differs from that of ``X``.

        Returns:
            np.float64 array of shape (num_instances,): The combined anomaly scores of the instances in order.
        """
        X = maybe_arrow_to_numpy(X)
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        if not self._can_batch():
            return super().fit_score(X, y)
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        spec = self._fused_members_spec()
        if (
            spec is not None
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and bool(np.isfinite(X).all())
            and y is None
        ):
            mode, w_list = self._ensemble_combine_args(len(self.models))
            self._sync_rust_rngs_for_members()
            arr = np.asarray(X, dtype=np.float64)
            out = _kernels.fused_ensemble_fit_score_batch(spec, arr, mode, w_list)
            self._sync_members_from_rust()
            if mode == "matrix":
                return np.asarray(self.ensembler.fit_transform(out), dtype=np.float64)
            return np.asarray(out, dtype=np.float64)
        matrix = np.column_stack([model.fit_score(X, y) for model in self.models])
        return np.asarray(self.ensembler.fit_transform(matrix), dtype=np.float64)

    def score_explain_partial(self, X: NDArray[Any]) -> tuple[float, NDArray[np.float64]]:
        """Returns the combined score and averaged feature attributions across all models.

        Only linear score aggregation (:class:`~pysad.transform.ensemble.AverageScoreEnsembler`)
        is supported because Shapley attributions are additive across linear combinations.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score and explain.

        Returns:
            tuple: ``(score, attributions)`` without modifying any constituent model.

        Raises:
            TypeError: If ``self.ensembler`` is not ``AverageScoreEnsembler`` or any member model
                does not support ``explain_partial`` or ``score_explain_partial``.
            ValueError: If ``X`` holds NaN or member attributions have incompatible shapes.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if not isinstance(self.ensembler, AverageScoreEnsembler):
            raise TypeError(
                "explain_partial requires a linear ensembler (AverageScoreEnsembler), "
                f"got {type(self.ensembler).__name__}."
            )
        scores: list[float] = []
        attrs: list[NDArray[np.float64]] = []
        for model in self.models:
            score_explain_fn = getattr(model, "score_explain_partial", None)
            if score_explain_fn is not None:
                s, a = score_explain_fn(X)
            else:
                explain_fn = getattr(model, "explain_partial", None)
                if explain_fn is None:
                    raise TypeError(f"{type(model).__name__} does not support explain_partial.")
                s = model.score_partial(X)
                a = explain_fn(X)
            arr = np.asarray(a, dtype=np.float64)
            if attrs and arr.shape != attrs[0].shape:
                raise ValueError(
                    f"Member attribution shapes do not match: {attrs[0].shape} vs {arr.shape}."
                )
            scores.append(float(s))
            attrs.append(arr)

        combined = float(self.ensembler.transform_partial(np.asarray(scores, dtype=np.float64)))
        mean_attr = np.mean(attrs, axis=0)
        return combined, np.asarray(mean_attr, dtype=np.float64)

    def explain_partial(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Returns averaged per-feature attributions across constituent models.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to explain.

        Returns:
            np.float64 array: Mean feature attributions across constituent models.

        Raises:
            TypeError: If ``self.ensembler`` is not ``AverageScoreEnsembler`` or any member model
                does not support ``explain_partial`` or ``score_explain_partial``.
            ValueError: If ``X`` holds NaN or member attributions have incompatible shapes.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if not isinstance(self.ensembler, AverageScoreEnsembler):
            raise TypeError(
                "explain_partial requires a linear ensembler (AverageScoreEnsembler), "
                f"got {type(self.ensembler).__name__}."
            )
        attrs: list[NDArray[np.float64]] = []
        for model in self.models:
            explain_fn = getattr(model, "explain_partial", None)
            if explain_fn is not None:
                a = explain_fn(X)
            else:
                score_explain_fn = getattr(model, "score_explain_partial", None)
                if score_explain_fn is None:
                    raise TypeError(f"{type(model).__name__} does not support explain_partial.")
                a = score_explain_fn(X)[1]
            arr = np.asarray(a, dtype=np.float64)
            if attrs and arr.shape != attrs[0].shape:
                raise ValueError(
                    f"Member attribution shapes do not match: {attrs[0].shape} vs {arr.shape}."
                )
            attrs.append(arr)
        return np.asarray(np.mean(attrs, axis=0), dtype=np.float64)


BaseModel._ensemble_cls = ModelEnsemble
