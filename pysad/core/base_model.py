from __future__ import annotations

import importlib
import inspect
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import wraps
from types import MethodType
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._iterate import _iterate
from pysad.core.base_postprocessor import BasePostprocessor, _PostprocessorChain
from pysad.core.base_transformer import BaseTransformer, _TransformerChain

_LENGTH_MISMATCH_ERROR = "X and y must have the same length."


def _to_float_score(score: float | np.number[Any] | NDArray[Any] | list[float]) -> float:
    """Converts a single-instance score to a Python float.

    Models may compute a score as a Python number, a NumPy scalar or a one-element array. This helper maps all of them to a plain ``float``.

    Args:
        score (float, np.number or array-like with one element): The score to convert.

    Returns:
        float: The score as a Python float.
    """
    if type(score) is float:
        return score
    if isinstance(score, int | np.floating | np.integer) and not isinstance(score, bool):
        return float(score)
    score = np.asarray(score)
    if score.size != 1:
        raise ValueError(
            f"Expected a single score for one instance, got an array of shape {score.shape}."
        )

    return float(score.reshape(-1)[0])


def _to_int_decision(label: int | bool | np.integer[Any] | NDArray[Any]) -> int:
    """Converts a binary decision label into a plain Python int (``0`` or ``1``)."""
    if type(label) is int and label in (0, 1):
        return label
    if isinstance(label, bool):
        return int(label)
    if isinstance(label, np.integer):
        val = int(label)
        if val in (0, 1):
            return val
        raise ValueError(f"Expected binary decision label 0 or 1, got {label!r}.")
    arr = np.asarray(label)
    if arr.size != 1:
        raise ValueError(
            f"Expected a single decision for one instance, got an array of shape {arr.shape}."
        )
    scalar = arr.reshape(-1)[0].item()
    if isinstance(scalar, bool | int | np.integer) and int(scalar) in (0, 1):
        return int(scalar)
    raise ValueError(f"Expected binary decision label 0 or 1, got {scalar!r}.")


_F64_DTYPE = np.dtype(np.float64)


def _has_nan(X: Any) -> bool:
    """Returns whether `X` is a floating or complex value/array containing NaN."""
    t = type(X)
    if t is float:
        return bool(X != X)
    if t is int:
        return False
    if t is np.ndarray:
        kind = X.dtype.kind
        if kind not in "fc":
            return False
        if X.size == 1 and kind == "f":
            v = X.item()
            return bool(v != v)
        if X.dtype == _F64_DTYPE and X.ndim == 1 and X.flags.c_contiguous:
            s = float(X.sum())
            return s != s and bool(np.isnan(X).any())
        return bool(np.isnan(X).any())
    if isinstance(X, np.ndarray):
        kind = X.dtype.kind
        if kind not in "fc":
            return False
        if X.size == 1 and kind == "f":
            v = X.item()
            return bool(v != v)
        return bool(np.isnan(X).any())
    x = np.asarray(X)
    return x.dtype.kind in "fc" and bool(np.isnan(x).any())


def _clean_numeric_batch(X: Any) -> bool:
    """Returns whether `X` is a numeric NumPy array free of NaN values."""
    return isinstance(X, np.ndarray) and (
        X.dtype.kind in "biu" or (X.dtype.kind in "fc" and not bool(np.isnan(X).any()))
    )


def _run_separate_fit_score(
    score_fn: Any,
    fit_fn: Any,
    X: NDArray[Any],
    y: NDArray[Any] | None,
    y_pred: NDArray[Any],
) -> None:
    """Evaluates separate `score_partial` then `fit_partial` over a clean numeric batch."""
    if y is None:
        for i in range(len(X)):
            xi = X[i]
            raw = score_fn(xi)
            y_pred[i] = raw if type(raw) is float else _to_float_score(raw)
            fit_fn(xi, None)
        return
    for i in range(len(X)):
        xi = X[i]
        raw = score_fn(xi)
        y_pred[i] = raw if type(raw) is float else _to_float_score(raw)
        fit_fn(xi, y[i])


def _run_combined_fit_score(
    fit_score_fn: Any,
    X: NDArray[Any],
    y: NDArray[Any] | None,
    y_pred: NDArray[Any],
) -> None:
    """Evaluates an overridden `fit_score_partial` over a clean numeric batch."""
    if y is None:
        for i in range(len(X)):
            raw = fit_score_fn(X[i], None)
            y_pred[i] = raw if type(raw) is float else _to_float_score(raw)
        return
    for i in range(len(X)):
        raw = fit_score_fn(X[i], y[i])
        y_pred[i] = raw if type(raw) is float else _to_float_score(raw)


def _returns_float_score(method: Callable[..., Any]) -> Callable[..., float]:
    """Wraps a single-instance scoring method so that it returns a Python float."""

    @wraps(method)
    def wrapper(self: BaseModel, *args: Any, **kwargs: Any) -> float:
        score = method(self, *args, **kwargs)
        return score if type(score) is float else _to_float_score(score)

    # Marks the method as wrapped, so that __init_subclass__ doesn't wrap it twice.
    marked: Any = wrapper
    marked._returns_float_score = True
    return wrapper


def _returns_int_decision(method: Callable[..., Any]) -> Callable[..., int]:
    """Wraps a single-instance decision method so that it returns 0 or 1 as int."""

    @wraps(method)
    def wrapper(self: BaseModel, *args: Any, **kwargs: Any) -> int:
        label = method(self, *args, **kwargs)
        return label if type(label) is int and label in (0, 1) else _to_int_decision(label)

    # Marks the method as wrapped, so that __init_subclass__ doesn't wrap it twice.
    marked: Any = wrapper
    marked._returns_int_decision = True
    return wrapper


def _rejects_nan_input(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wraps a single-instance method so that it rejects NaN input.

    Every numeric instance is checked for NaN before the method runs, and a ``ValueError`` that
    names the model is raised when it holds one, so the model is left unchanged. Input of a
    non-numeric dtype is passed through untouched.
    """

    @wraps(method)
    def wrapper(self: BaseModel, X: Any, *args: Any, **kwargs: Any) -> Any:
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        return method(self, X, *args, **kwargs)

    # Marks the method as wrapped, so that __init_subclass__ doesn't wrap it twice.
    marked: Any = wrapper
    marked._rejects_nan_input = True
    return wrapper


def _rejects_nan_input_single(method: Callable[..., Any]) -> Callable[..., Any]:
    """Single-instance NaN wrapper delegating 1-D contiguous float64 checks to Rust when enabled."""

    @wraps(method)
    def wrapper(self: BaseModel, X: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            self._rust_validates_1d_f64
            and type(X) is np.ndarray
            and X.ndim == 1
            and X.dtype == _F64_DTYPE
            and X.flags.c_contiguous
            and not _kernels._verify_active
            and self._rust_engine is not None
        ):
            return method(self, X, *args, **kwargs)
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")

        return method(self, X, *args, **kwargs)

    marked: Any = wrapper
    marked._rejects_nan_input = True
    return wrapper


def _wrap_method_if_needed(
    cls: type,
    name: str,
    flag_attr: str,
    wrapper: Callable[..., Any],
) -> None:
    """Wraps a method of ``cls`` with ``wrapper`` unless it is already wrapped.

    The method is looked up only in ``cls.__dict__`` so subclasses control their
    own wrapping instead of inheriting a wrapped version from a parent. A method
    is skipped when it already carries ``flag_attr`` as a truthy attribute, which
    prevents double wrapping.

    Args:
        cls: The class whose method may be wrapped.
        name: The method name to wrap.
        flag_attr: The attribute that marks an already-wrapped method.
        wrapper: The decorator to apply when the method is not yet wrapped.
    """
    method = cls.__dict__.get(name)
    if callable(method) and not getattr(method, flag_attr, False):
        setattr(cls, name, wrapper(method))


class BaseModel(ABC):
    """Abstract base class for the models.

    Single-instance methods (`score_partial` and `fit_score_partial`) always return a Python `float`, and batch methods (`score` and `fit_score`) return a `np.float64` array of shape (num_instances,). Subclasses may compute a score as a NumPy scalar or a one-element array; it is converted to a `float` automatically.

    Every model rejects an instance that holds NaN with a `ValueError` that names the model,
    from every public entry point, before any of its methods run; the model is left unchanged.
    """

    __bibtex__: ClassVar[str | None] = None
    _input_kind: ClassVar[Literal["multivariate", "univariate", "timestamped", "edge"]] = (
        "multivariate"
    )
    _output_kind: ClassVar[Literal["score", "probability", "decision"]] = "score"
    _has_decision_rule: ClassVar[bool] = False
    _is_detector: ClassVar[bool] = True
    _detector_doc: ClassVar[tuple[str, str, str] | None] = None
    _pipeline_cls: ClassVar[Callable[..., BaseModel] | None] = None
    _ensemble_cls: ClassVar[Callable[..., BaseModel] | None] = None
    _rust_validates_1d_f64: ClassVar[bool] = False
    _rust_engine: Any = None
    _raw_fit_partial: Callable[..., Any]
    _raw_score_partial: Callable[..., Any]
    _raw_fit_score_partial: Callable[..., Any] | None = None

    @classmethod
    def _effective_input_kind(cls) -> Literal["multivariate", "univariate", "timestamped", "edge"]:
        """Returns the model's effective input kind, treating modules using ``check_univariate`` as univariate."""
        kind = cls._input_kind
        if kind != "multivariate":
            return kind
        mod = sys.modules.get(cls.__module__)
        if mod is not None and hasattr(mod, "check_univariate"):
            return "univariate"
        return kind

    @classmethod
    def _required_init_params(cls) -> tuple[str, ...]:
        """Returns names of required constructor parameters without defaults."""
        sig = inspect.signature(cls.__init__)
        return tuple(
            p.name
            for p in sig.parameters.values()
            if p.name != "self"
            and p.default is inspect.Parameter.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        for name in ("score_partial", "fit_score_partial"):
            _wrap_method_if_needed(cls, name, "_returns_float_score", _returns_float_score)

        for name in ("predict_partial", "fit_predict_partial"):
            _wrap_method_if_needed(cls, name, "_returns_int_decision", _returns_int_decision)

        # The batch names are here for subclasses that override them and bypass the wrapped
        # single-instance methods, such as the pyod integrations scoring a whole window at once.
        for name in (
            "fit",
            "score",
            "fit_score",
            "predict",
            "fit_predict",
            "predict_partial",
            "fit_predict_partial",
        ):
            _wrap_method_if_needed(cls, name, "_rejects_nan_input", _rejects_nan_input)

        for name in ("fit_partial", "score_partial", "fit_score_partial"):
            _wrap_method_if_needed(cls, name, "_rejects_nan_input", _rejects_nan_input_single)

        cls._raw_fit_partial = inspect.unwrap(cls.fit_partial)
        cls._raw_score_partial = inspect.unwrap(cls.score_partial)
        raw_fit_score = inspect.unwrap(cls.fit_score_partial)
        cls._raw_fit_score_partial = (
            None if raw_fit_score is BaseModel.fit_score_partial else raw_fit_score
        )

    @property
    def output_kind(self) -> Literal["score", "probability", "decision"]:
        """Output kind produced by this model."""
        return self._output_kind

    def _can_predict(self) -> bool:
        return self.output_kind == "decision" or self._has_decision_rule

    def _decide_from_score(self, score: float) -> int:
        if self.output_kind == "decision":
            return 1 if score > 0.0 else 0
        raise TypeError(
            f"{type(self).__name__} produces continuous outputs (output_kind={self.output_kind!r}) "
            "without an intrinsic decision rule. Pipe it into ThresholdFilter or QuantileFilter "
            "to call predict_partial."
        )

    @abstractmethod
    def fit_partial(self, X: NDArray[Any], y: int | None = None) -> BaseModel:
        """Updates the model with the next instance.

        The model keeps no reference to ``X``, so the caller can change ``X`` after the call returns.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int or None): The label of the instance. Models that do not use labels ignore it (Default=None).

        Raises:
            ValueError: If `X` holds NaN.

        Returns:
            object: The model itself.
        """
        pass

    @abstractmethod
    def score_partial(self, X: NDArray[Any]) -> float:
        """Scores the anomalousness of the next instance. This method neither changes nor keeps ``X``.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.

        Raises:
            ValueError: If `X` holds NaN.
        """
        pass

    def fit_score_partial(self, X: NDArray[Any], y: int | None = None) -> float:
        """Scores the next instance with the model from the earlier instances, and then updates the model with it.

        This order is prequential evaluation, also called test-then-train. The model never scores an instance that it learned from.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit and score.
            y (int or None): The label of the instance. Models that do not use labels ignore it (Default=None).

        Raises:
            ValueError: If `X` holds NaN.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        cls = type(self)
        raw_score = cls._raw_score_partial(self, X)
        score = raw_score if type(raw_score) is float else _to_float_score(raw_score)
        cls._raw_fit_partial(self, X, y)

        return score

    def fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> BaseModel:
        """Fits the model to all instances in order.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit, in order.
            y (np.int32 array of shape (num_instances,)): The labels of the instances, in order. Models that do not use labels ignore them (Default=None).

        Raises:
            ValueError: If any instance in `X` holds NaN, at the first instance that does.

        Returns:
            object: The model itself.
        """
        from pysad.core._arrow import maybe_arrow_to_numpy

        X = maybe_arrow_to_numpy(X)
        if _clean_numeric_batch(X):
            if y is not None and len(X) != len(y):
                raise ValueError(_LENGTH_MISMATCH_ERROR)
            fit_fn = MethodType(type(self)._raw_fit_partial, self)
            if y is None:
                for i in range(len(X)):
                    fit_fn(X[i], None)
            else:
                for i in range(len(X)):
                    fit_fn(X[i], y[i])
            return self

        for xi, yi in _iterate(X, y):
            self.fit_partial(xi, yi)

        return self

    def score(self, X: NDArray[Any]) -> NDArray[Any]:
        """Scores all instances in order with ``score_partial``.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to score, in order.

        Raises:
            ValueError: If any instance in `X` holds NaN, at the first instance that does.

        Returns:
            np.float64 array of shape (num_instances,): The anomalousness scores of the instances in order.
        """
        from pysad.core._arrow import maybe_arrow_to_numpy

        X = maybe_arrow_to_numpy(X)
        if _clean_numeric_batch(X):
            y_pred = np.empty(len(X), dtype=np.float64)
            score_fn = MethodType(type(self)._raw_score_partial, self)
            for i in range(len(X)):
                raw = score_fn(X[i])
                y_pred[i] = raw if type(raw) is float else _to_float_score(raw)
            return y_pred

        return np.array(
            [_to_float_score(self.score_partial(xi)) for xi, _ in _iterate(X)],
            dtype=np.float64,
        )

    def fit_score(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Applies ``fit_score_partial`` to each instance in order and returns the scores.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit, in order.
            y (np.int32 array of shape (num_instances, )): The labels of the instances, in order. Models that do not use labels ignore them (Default=None).

        Raises:
            ValueError: If any instance in `X` holds NaN, at the first instance that does.

        Returns:
            np.float64 array of shape (num_instances,): The anomalousness scores of the instances in order.
        """
        from pysad.core._arrow import maybe_arrow_to_numpy

        X = maybe_arrow_to_numpy(X)
        if not _clean_numeric_batch(X):
            return np.array(
                [_to_float_score(self.fit_score_partial(xi, yi)) for xi, yi in _iterate(X, y)],
                dtype=np.float64,
            )

        if y is not None and len(X) != len(y):
            raise ValueError(_LENGTH_MISMATCH_ERROR)
        y_pred = np.empty(len(X), dtype=np.float64)
        cls = type(self)
        if cls._raw_fit_score_partial is None:
            _run_separate_fit_score(
                MethodType(cls._raw_score_partial, self),
                MethodType(cls._raw_fit_partial, self),
                X,
                y,
                y_pred,
            )
            return y_pred

        _run_combined_fit_score(MethodType(cls._raw_fit_score_partial, self), X, y, y_pred)
        return y_pred

    def fit_score_stream(self, chunks: Any) -> Any:
        """Yield anomaly score arrays across a stream of NumPy, Arrow, or Polars chunks."""
        from pysad.core._arrow import iter_arrow_or_numpy_chunks

        for chunk in iter_arrow_or_numpy_chunks(chunks):
            yield self.fit_score(chunk)

    def predict_partial(self, X: NDArray[Any]) -> int:
        """Predicts a binary anomaly label for one instance without learning.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to predict.

        Returns:
            int: 1 for anomaly or 0 for normal.

        Raises:
            TypeError: If this model has no binary output or decision rule.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if not self._can_predict():
            self._decide_from_score(0.0)
        score = self.score_partial(X)
        return _to_int_decision(self._decide_from_score(score))

    def fit_predict_partial(self, X: NDArray[Any], y: int | None = None) -> int:
        """Predicts a binary anomaly label for one instance, then updates the model.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to predict and fit.
            y (int or None): The label of the instance. Models that do not use labels ignore it
                (Default=None).

        Returns:
            int: 1 for anomaly or 0 for normal.

        Raises:
            TypeError: If this model has no binary output or decision rule.
            ValueError: If ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if not self._can_predict():
            self._decide_from_score(0.0)
        cls = type(self)
        raw_score = cls._raw_score_partial(self, X)
        score = raw_score if type(raw_score) is float else _to_float_score(raw_score)
        decision = _to_int_decision(self._decide_from_score(score))
        cls._raw_fit_partial(self, X, y)
        return decision

    def predict(self, X: NDArray[Any]) -> NDArray[np.int64]:
        """Predicts binary anomaly labels for all instances in order without learning.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to predict.

        Returns:
            np.int64 array of shape (num_instances,): Predicted binary labels (0 or 1).

        Raises:
            TypeError: If this model has no binary output or decision rule.
            ValueError: If any instance in ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if not self._can_predict():
            self._decide_from_score(0.0)
        if _clean_numeric_batch(X):
            preds = np.empty(len(X), dtype=np.int64)
            for i in range(len(X)):
                preds[i] = self.predict_partial(X[i])
            return preds
        return np.array([self.predict_partial(xi) for xi, _ in _iterate(X)], dtype=np.int64)

    def fit_predict(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.int64]:
        """Applies ``fit_predict_partial`` to each instance in order.

        Args:
            X (np.float64 array of shape (num_instances, num_features)): The instances to fit and
                predict, in order.
            y (np.int32 array of shape (num_instances,) or None): Optional instance labels
                (Default=None).

        Returns:
            np.int64 array of shape (num_instances,): Predicted binary labels (0 or 1).

        Raises:
            TypeError: If this model has no binary output or decision rule.
            ValueError: If ``X`` and ``y`` lengths differ, or if any instance in ``X`` holds NaN.
        """
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        if y is not None and len(X) != len(y):
            raise ValueError(_LENGTH_MISMATCH_ERROR)
        if not self._can_predict():
            self._decide_from_score(0.0)
        if _clean_numeric_batch(X):
            preds = np.empty(len(X), dtype=np.int64)
            if y is None:
                for i in range(len(X)):
                    preds[i] = self.fit_predict_partial(X[i], None)
            else:
                for i in range(len(X)):
                    preds[i] = self.fit_predict_partial(X[i], y[i])
            return preds
        return np.array(
            [self.fit_predict_partial(xi, yi) for xi, yi in _iterate(X, y)],
            dtype=np.int64,
        )

    @staticmethod
    def _make_pipeline(
        model: BaseModel,
        preprocessors: tuple[BaseTransformer, ...] = (),
        postprocessors: tuple[BasePostprocessor, ...] = (),
    ) -> BaseModel:
        pipeline_cls = BaseModel._pipeline_cls
        if pipeline_cls is None:
            pipeline_cls = importlib.import_module("pysad.models.stream_pipeline").StreamPipeline
        return pipeline_cls(model, preprocessors=preprocessors, postprocessors=postprocessors)

    def __or__(self, other: BasePostprocessor) -> BaseModel:
        """Chains this model with a postprocessor or postprocessor chain into a StreamPipeline."""
        if isinstance(other, BasePostprocessor):
            p_steps = other.steps if isinstance(other, _PostprocessorChain) else (other,)
            return self._make_pipeline(self, postprocessors=p_steps)
        return NotImplemented

    def __ror__(self, other: BaseTransformer) -> BaseModel:
        """Chains a transformer or transformer chain before this model into a StreamPipeline."""
        if isinstance(other, BaseTransformer):
            t_steps = other.steps if isinstance(other, _TransformerChain) else (other,)
            return self._make_pipeline(self, preprocessors=t_steps)
        return NotImplemented

    @staticmethod
    def _make_ensemble(models: tuple[BaseModel, ...]) -> BaseModel:
        ensemble_cls = BaseModel._ensemble_cls
        if ensemble_cls is None:
            ensemble_cls = importlib.import_module("pysad.models.model_ensemble").ModelEnsemble
        return ensemble_cls(models)

    def __and__(self, other: BaseModel) -> BaseModel:
        """Combines this model with another model (or default ensemble) into a ModelEnsemble."""
        if isinstance(other, BaseModel):
            left: tuple[BaseModel, ...] = (
                cast(tuple[BaseModel, ...], self.models)
                if getattr(self, "_default_ensembler", False) and hasattr(self, "models")
                else (self,)
            )
            right: tuple[BaseModel, ...] = (
                cast(tuple[BaseModel, ...], other.models)
                if getattr(other, "_default_ensembler", False) and hasattr(other, "models")
                else (other,)
            )
            return self._make_ensemble((*left, *right))
        return NotImplemented

    def _score_and_explain_partial(
        self,
        X: NDArray[np.float64],
        explain_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ) -> tuple[float, NDArray[np.float64]]:
        if _has_nan(X):
            raise ValueError(f"{type(self).__name__} does not accept NaN values.")
        return self.score_partial(X), explain_fn(X)
