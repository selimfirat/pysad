from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel, _has_nan
from pysad.core.base_postprocessor import BasePostprocessor, _PostprocessorChain
from pysad.core.base_transformer import BaseTransformer, _TransformerChain

_FUSABLE_PRE_ENGINES = tuple(
    cls
    for cls in (
        _kernels.StandardScalerEngine,
        _kernels.OneShotStlEngine,
        _kernels.MinMaxScalerEngine,
        _kernels.InstanceStandardScalerEngine,
        _kernels.InstanceUnitNormScalerEngine,
        _kernels.ShingleTransformerEngine,
        _kernels.SeasonalTrendDecomposerEngine,
        _kernels.StreamhashProjectorEngine,
    )
    if cls is not None
)
_FUSABLE_POST_ENGINES = tuple(
    cls
    for cls in (
        _kernels.ConformalEngine,
        _kernels.AveragePostprocessorEngine,
        _kernels.MaxPostprocessorEngine,
        _kernels.MedianPostprocessorEngine,
        _kernels.ThresholdFilterEngine,
        _kernels.QuantileFilterEngine,
        _kernels.NonparametricDynamicThresholdEngine,
        _kernels.ZScorePostprocessorEngine,
        _kernels.GaussianTailCalibratorEngine,
        _kernels.AnomalyLikelihoodCalibratorEngine,
        _kernels.SpotCalibratorEngine,
        _kernels.ConformalTsfmCalibratorEngine,
    )
    if cls is not None
)
_FUSABLE_DET_ENGINES = _kernels.DETECTOR_ENGINES


class StreamPipeline(BaseModel):
    """Chains preprocessors, a detector and postprocessors into one model.

    Each instance goes through the preprocessors in order, then the detector, and then the postprocessors in order. Calibrators, such as :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator`, are postprocessors, so a calibrator goes last in ``postprocessors``. The pipeline is a model, so it has the same methods as a detector and can go where a detector goes, for example into an evaluation loop or next to other detectors in an ensemble.

    ``fit_score_partial`` is the loop of :doc:`/guides/pipelines`: each preprocessor calls ``fit_transform_partial``, the detector calls ``fit_score_partial``, and each postprocessor calls ``fit_transform_partial``. ``fit_partial`` does the same and discards the score, so that the postprocessors learn the scores of the detector. ``score_partial`` calls ``transform_partial`` of each stage and ``score_partial`` of the detector, and fits no stage. A postprocessor such as :class:`~pysad.transform.postprocessing.AveragePostprocessor` returns a statistic of the fitted scores only, so with it ``score_partial`` does not depend on the instance.

    The pipeline fits the stages that you pass, and does not copy them.

    Args:
        model (BaseModel): The detector that scores the preprocessed instances.
        preprocessors (sequence of BaseTransformer): The transformers to apply to each instance, in order (Default=()).
        postprocessors (sequence of BasePostprocessor): The postprocessors and calibrators to apply to each score, in order (Default=()).
    """

    _is_detector: ClassVar[bool] = False

    def __init__(
        self,
        model: BaseModel,
        preprocessors: Sequence[BaseTransformer] = (),
        postprocessors: Sequence[BasePostprocessor] = (),
    ) -> None:
        kind = model.output_kind
        for postprocessor in postprocessors:
            if kind == "decision" and postprocessor.output_kind == "probability":
                raise ValueError(
                    f"Cannot apply probability calibrator {type(postprocessor).__name__} "
                    "after a binary decision output."
                )
            kind = postprocessor.output_kind
        self.model = model
        self.preprocessors: tuple[BaseTransformer, ...] = tuple(preprocessors)
        self.postprocessors: tuple[BasePostprocessor, ...] = tuple(postprocessors)

    @property
    def output_kind(self) -> Literal["score", "probability", "decision"]:
        """Output kind produced by the final stage of the pipeline."""
        if self.postprocessors:
            return self.postprocessors[-1].output_kind
        return self.model.output_kind

    def _can_predict(self) -> bool:
        if self.postprocessors:
            return self.postprocessors[-1]._can_predict()
        return self.model._can_predict()

    def _decide_from_score(self, score: float) -> int:
        if self.postprocessors:
            return self.postprocessors[-1]._decide_from_score(score)
        return self.model._decide_from_score(score)

    def __or__(self, other: BasePostprocessor) -> StreamPipeline:
        """Appends a postprocessor or postprocessor chain to this pipeline."""
        if isinstance(other, BasePostprocessor):
            p_steps = other.steps if isinstance(other, _PostprocessorChain) else (other,)
            return StreamPipeline(
                self.model,
                preprocessors=self.preprocessors,
                postprocessors=(*self.postprocessors, *p_steps),
            )
        return NotImplemented

    def __ror__(self, other: BaseTransformer) -> StreamPipeline:
        """Prepends a preprocessor or preprocessor chain to this pipeline."""
        if isinstance(other, BaseTransformer):
            t_steps = other.steps if isinstance(other, _TransformerChain) else (other,)
            return StreamPipeline(
                self.model,
                preprocessors=(*t_steps, *self.preprocessors),
                postprocessors=self.postprocessors,
            )
        return NotImplemented

    def fit_partial(self, X: Any, y: int | None = None) -> StreamPipeline:
        """Updates every stage with the next instance, as ``fit_score_partial`` does.

        Args:
            X (np.float64 array of shape (num_features,) or Any): The instance to fit.
            y (int or None): The label of the instance, passed to the detector (Default=None).

        Returns:
            object: The pipeline itself.
        """
        self.fit_score_partial(X, y)
        return self

    def score_partial(self, X: Any) -> float:
        """Scores the next instance with every stage, and fits no stage.

        Args:
            X (np.float64 array of shape (num_features,) or Any): The instance to score.

        Returns:
            float: The output of the last stage. Higher scores represent more anomalous
                instances, consistent with the output kind of the last model or postprocessor
                in the pipeline.
        """
        for preprocessor in self.preprocessors:
            X = preprocessor.transform_partial(X)
        score = self.model.score_partial(X)
        for postprocessor in self.postprocessors:
            score = postprocessor.transform_partial(score)

        return score

    def fit_score_partial(self, X: Any, y: int | None = None) -> float:
        """Fits every stage with the next instance and returns the output of the last stage.

        The detector scores the instance before it fits it, as in ``BaseModel.fit_score_partial``.

        Args:
            X (np.float64 array of shape (num_features,) or Any): The instance to fit and score.
            y (int or None): The label of the instance, passed to the detector (Default=None).

        Returns:
            float: The output of the last stage.
        """
        for preprocessor in self.preprocessors:
            X = preprocessor.fit_transform_partial(X)
        score = self.model.fit_score_partial(X, y)
        for postprocessor in self.postprocessors:
            score = postprocessor.fit_transform_partial(score)

        return score

    def fit(self, X: Any, y: NDArray[Any] | None = None) -> StreamPipeline:
        """Fits every stage to all instances in order.

        Args:
            X (np.float64 array of shape (num_instances, num_features) or Sequence[Any]): The instances to fit, in order.
            y (np.int32 array of shape (num_instances,)): The labels of the instances, passed to the detector (Default=None).

        Returns:
            object: The pipeline itself.
        """
        self.fit_score(X, y)
        return self

    def _fused_engines(self) -> tuple[list[Any], Any, list[Any]] | None:
        if _kernels.fused_pipeline_fit_score is None or _kernels.is_verify_mode():
            return None
        pre_engines: list[Any] = []
        for pre in self.preprocessors:
            eng = getattr(pre, "_rust_engine", None)
            if not _FUSABLE_PRE_ENGINES or not isinstance(eng, _FUSABLE_PRE_ENGINES):
                return None
            pre_engines.append(eng)
        det_eng = getattr(self.model, "_rust_engine", None)
        if not _FUSABLE_DET_ENGINES or not isinstance(det_eng, _FUSABLE_DET_ENGINES):
            return None
        post_engines: list[Any] = []
        for post in self.postprocessors:
            eng = getattr(post, "_rust_engine", None)
            if not _FUSABLE_POST_ENGINES or not isinstance(eng, _FUSABLE_POST_ENGINES):
                return None
            post_engines.append(eng)
        return pre_engines, det_eng, post_engines

    def _sync_stages_from_rust(self) -> None:
        for stage in (*self.preprocessors, self.model, *self.postprocessors):
            sync = getattr(stage, "_sync_from_rust", None)
            if sync is not None:
                sync()
            else:
                sync_light = getattr(stage, "_sync_light", None)
                if sync_light is not None:
                    sync_light()

    def score(self, X: Any) -> NDArray[Any]:
        """Scores all instances in order with every stage, fitting no stage.

        Args:
            X (np.float64 array of shape (num_instances, num_features) or Sequence[Any]): The instances to score, in order.

        Returns:
            np.float64 array of shape (num_instances,): The outputs of the last stage in order.
        """
        X = maybe_arrow_to_numpy(X)
        engines = self._fused_engines()
        if (
            engines is not None
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and bool(np.isfinite(X).all())
        ):
            pre_engines, det_eng, post_engines = engines
            arr = np.asarray(X, dtype=np.float64)
            return np.asarray(
                _kernels.fused_pipeline_score(pre_engines, det_eng, post_engines, arr),
                dtype=np.float64,
            )
        for preprocessor in self.preprocessors:
            X = preprocessor.transform(X)
        scores = self.model.score(X)
        for postprocessor in self.postprocessors:
            scores = postprocessor.transform(scores)

        return np.asarray(scores, dtype=np.float64)

    def fit_score(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Fits every stage to all instances in order and returns the outputs of the last stage.

        Args:
            X (np.float64 array of shape (num_instances, num_features) or Sequence[Any]): The instances to fit and score, in order.
            y (np.int32 array of shape (num_instances,)): The labels of the instances, passed to the detector (Default=None).

        Returns:
            np.float64 array of shape (num_instances,): The outputs of the last stage in order.
        """
        X = maybe_arrow_to_numpy(X)
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        engines = self._fused_engines()
        if (
            engines is not None
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and bool(np.isfinite(X).all())
        ):
            pre_engines, det_eng, post_engines = engines
            _kernels.sync_rust_rng(self.model, det_eng)
            arr = np.asarray(X, dtype=np.float64)
            out = np.asarray(
                _kernels.fused_pipeline_fit_score(pre_engines, det_eng, post_engines, arr),
                dtype=np.float64,
            )
            self._sync_stages_from_rust()
            return out
        for preprocessor in self.preprocessors:
            X = preprocessor.fit_transform(X)
        scores = self.model.fit_score(X, y)
        for postprocessor in self.postprocessors:
            scores = postprocessor.fit_transform(scores)

        return np.asarray(scores, dtype=np.float64)

    def predict_partial(self, X: Any) -> int:
        """Predicts a binary anomaly label for one instance without fitting any stage."""
        if not self._can_predict():
            self._decide_from_score(0.0)
        for preprocessor in self.preprocessors:
            X = preprocessor.transform_partial(X)
        if not self.postprocessors:
            return self.model.predict_partial(X)
        score = self.model.score_partial(X)
        for postprocessor in self.postprocessors:
            score = postprocessor.transform_partial(score)
        return self.postprocessors[-1]._decide_from_score(score)

    def fit_predict_partial(self, X: Any, y: int | None = None) -> int:
        """Fits every stage on one instance and returns a binary anomaly decision."""
        if not self._can_predict():
            self._decide_from_score(0.0)
        for preprocessor in self.preprocessors:
            X = preprocessor.fit_transform_partial(X)
        if not self.postprocessors:
            return self.model.fit_predict_partial(X, y)
        score = self.model.fit_score_partial(X, y)
        for postprocessor in self.postprocessors:
            score = postprocessor.fit_transform_partial(score)
        return self.postprocessors[-1]._decide_from_score(score)

    def predict(self, X: Any) -> NDArray[np.int64]:
        """Predicts binary anomaly labels for all instances in order without fitting."""
        if not self._can_predict():
            self._decide_from_score(0.0)
        for preprocessor in self.preprocessors:
            X = preprocessor.transform(X)
        if not self.postprocessors:
            return self.model.predict(X)
        scores = self.model.score(X)
        for postprocessor in self.postprocessors:
            scores = postprocessor.transform(scores)
        last = self.postprocessors[-1]
        if last.output_kind == "decision":
            return np.asarray(scores > 0.0, dtype=np.int64)
        decide = last._decide_from_score
        return np.array([decide(float(s)) for s in scores], dtype=np.int64)

    def fit_predict(self, X: Any, y: NDArray[Any] | None = None) -> NDArray[np.int64]:
        """Fits every stage on all instances in order and returns binary anomaly labels."""
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        if not self._can_predict():
            self._decide_from_score(0.0)
        for preprocessor in self.preprocessors:
            X = preprocessor.fit_transform(X)
        if not self.postprocessors:
            return self.model.fit_predict(X, y)
        scores = self.model.fit_score(X, y)
        for postprocessor in self.postprocessors[:-1]:
            scores = postprocessor.fit_transform(scores)
        last = self.postprocessors[-1]
        if last.output_kind == "decision":
            scores = last.fit_transform(scores)
            return np.asarray(scores > 0.0, dtype=np.int64)
        decide = last._decide_from_score
        return np.array(
            [decide(last.fit_transform_partial(float(s))) for s in scores], dtype=np.int64
        )

    def score_explain_partial(self, X: Any) -> tuple[float, NDArray[np.float64]]:
        """Returns the pipeline anomaly score and detector feature attributions without fitting.

        Attributions are computed in the feature space seen by ``self.model`` (after any
        preprocessors) without modifying any stage.

        Args:
            X: Input instance passed through preprocessors and the detector.

        Returns:
            tuple: ``(score, attributions)`` where ``score`` is postprocessed and ``attributions``
            come from ``self.model``.

        Raises:
            TypeError: If ``self.model`` does not support ``explain_partial`` or
                ``score_explain_partial``.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        score_explain_fn = getattr(self.model, "score_explain_partial", None)
        explain_fn = getattr(self.model, "explain_partial", None)
        if score_explain_fn is None and explain_fn is None:
            raise TypeError(f"{type(self.model).__name__} does not support explain_partial.")

        x_cur = X
        for preprocessor in self.preprocessors:
            x_cur = preprocessor.transform_partial(x_cur)
        if _has_nan(x_cur):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        if score_explain_fn is not None:
            score, attr = score_explain_fn(x_cur)
        elif explain_fn is not None:
            score = self.model.score_partial(x_cur)
            attr = explain_fn(x_cur)
        else:
            raise TypeError(f"{type(self.model).__name__} does not support explain_partial.")

        for postprocessor in self.postprocessors:
            score = postprocessor.transform_partial(score)
        return float(score), np.asarray(attr, dtype=np.float64)

    def explain_partial(self, X: Any) -> NDArray[np.float64]:
        """Returns per-feature attributions from ``self.model`` after preprocessing.

        Args:
            X: Input instance passed through preprocessors without fitting.

        Returns:
            np.float64 array: Feature attributions from ``self.model``.

        Raises:
            TypeError: If ``self.model`` does not support ``explain_partial`` or
                ``score_explain_partial``.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        explain_fn = getattr(self.model, "explain_partial", None)
        score_explain_fn = getattr(self.model, "score_explain_partial", None)
        if explain_fn is None and score_explain_fn is None:
            raise TypeError(f"{type(self.model).__name__} does not support explain_partial.")

        x_cur = X
        for preprocessor in self.preprocessors:
            x_cur = preprocessor.transform_partial(x_cur)
        if _has_nan(x_cur):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        if explain_fn is not None:
            return np.asarray(explain_fn(x_cur), dtype=np.float64)
        if score_explain_fn is not None:
            return np.asarray(score_explain_fn(x_cur)[1], dtype=np.float64)
        raise TypeError(f"{type(self.model).__name__} does not support explain_partial.")


BaseModel._pipeline_cls = StreamPipeline
