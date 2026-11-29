"""MCP tool definitions for PySAD streaming anomaly detection.

This module provides auto-discovered tools for all PySAD detectors, drift meters,
and explainability methods. Tools are registered with the MCP server to expose
PySAD functionality to AI assistants.
"""

from __future__ import annotations

import contextlib
import inspect
import json
from typing import Any, cast

import numpy as np
from mcp.server.mcpserver import MCPServer

from pysad.models import __all__ as MODEL_NAMES
from pysad.statistics import __all__ as STAT_NAMES


def _default_kwargs(cls: type) -> dict[str, Any]:
    """Defaults for a tool: a fixed seed when the class takes one, else the class defaults."""
    return {"random_state": 42} if "random_state" in inspect.signature(cls).parameters else {}


def _get_model_class(name: str) -> type:
    """Get a model class by name from pysad.models."""
    import pysad.models as models_module

    if not hasattr(models_module, name):
        raise ValueError(f"Model {name} not found in pysad.models")
    return cast(type, getattr(models_module, name))


def _get_stat_class(name: str) -> type:
    """Get a statistic class by name from pysad.statistics."""
    import pysad.statistics as stats_module

    if not hasattr(stats_module, name):
        raise ValueError(f"Statistic {name} not found in pysad.statistics")
    return cast(type, getattr(stats_module, name))


def _instantiate_with_defaults(
    cls: type, user_kwargs: dict[str, Any], defaults: dict[str, Any]
) -> Any:
    """Instantiate a class with user kwargs merged with defaults."""
    merged = {**defaults, **user_kwargs}
    # Filter to only valid constructor parameters
    sig = inspect.signature(cls)
    valid_params = {k: v for k, v in merged.items() if k in sig.parameters}
    return cls(**valid_params)


def _serialize_numpy(obj: Any) -> Any:
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _serialize_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_numpy(v) for v in obj]
    return obj


def _get_param_info(cls: type) -> dict[str, dict[str, Any]]:
    """Extract parameter info from a class constructor."""
    sig = inspect.signature(cls)
    params: dict[str, dict[str, Any]] = {}
    for p in sig.parameters.values():
        if p.name == "self":
            continue
        ann = p.annotation
        if ann == inspect.Parameter.empty:
            type_name = "Any"
        elif isinstance(ann, str):
            type_name = ann
        elif hasattr(ann, "__name__"):
            type_name = ann.__name__
        else:
            type_name = str(ann)
        params[p.name] = {
            "type": type_name,
            "default": p.default if p.default != inspect.Parameter.empty else None,
        }
    return params


def _ann_from_str(ann_str: str) -> type:
    """Convert annotation string to type."""
    if ann_str == "int":
        return int
    if ann_str == "float":
        return float
    if ann_str == "str":
        return str
    if ann_str == "bool":
        return bool
    return Any


def _create_detector_tool(
    mcp: MCPServer, name: str, model_class: type, defaults: dict[str, Any]
) -> None:
    """Create and register a detector tool with explicit parameters."""
    param_info = _get_param_info(model_class)

    # Build the function signature dynamically
    params: list[inspect.Parameter] = [
        inspect.Parameter(
            "data",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=list[list[float]] | list[float],
        ),
        inspect.Parameter(
            "fit", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=bool, default=True
        ),
    ]
    for param_name, info in param_info.items():
        default = info["default"]
        ann = _ann_from_str(info["type"])
        params.append(
            inspect.Parameter(
                param_name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=ann, default=default
            )
        )

    sig = inspect.Signature(params)

    async def detector_tool(
        data: list[list[float]] | list[float],
        fit: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a PySAD streaming anomaly detector on data."""
        try:
            detector = _instantiate_with_defaults(model_class, kwargs, defaults)

            # Convert input to numpy array
            X = np.array(data, dtype=np.float64)
            if X.ndim == 1:
                X = X.reshape(1, -1)

            scores = []
            for x in X:
                if fit:
                    score = detector.fit_score_partial(x)
                else:
                    score = detector.score_partial(x)
                scores.append(float(score))

            result = {
                "detector": name,
                "scores": scores,
                "num_instances": len(scores),
                "parameters": _serialize_numpy({**defaults, **kwargs}),
            }

            # Add model-specific info if available
            if hasattr(detector, "window_"):
                result["window_size"] = len(detector.window_)
            if hasattr(detector, "trees_"):
                result["num_trees"] = len(detector.trees_)

            return result
        except Exception as e:
            return {"error": str(e), "detector": name}

    # Set the signature on the function
    tool_ref: Any = detector_tool
    tool_ref.__signature__ = sig
    detector_tool.__doc__ = f"""Run PySAD {name} streaming anomaly detector.

Parameters:
{json.dumps(param_info, indent=2)}

Args:
    data: Input data as list of feature vectors or single vector.
    fit: Whether to fit the model (True) or only score (False).

Returns:
    Dictionary with anomaly scores and model info.
"""

    # Register the tool
    mcp.tool(name=f"pysad_{name.lower()}", description=f"PySAD {name} streaming anomaly detector")(
        detector_tool
    )


def _create_stat_tool(
    mcp: MCPServer, name: str, stat_class: type, defaults: dict[str, Any]
) -> None:
    """Create and register a statistic tool with explicit parameters."""
    param_info = _get_param_info(stat_class)

    params: list[inspect.Parameter] = [
        inspect.Parameter("data", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=list[float]),
    ]
    for param_name, info in param_info.items():
        default = info["default"]
        ann = _ann_from_str(info["type"])
        params.append(
            inspect.Parameter(
                param_name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=ann, default=default
            )
        )

    sig = inspect.Signature(params)

    async def stat_tool(
        data: list[float],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a PySAD drift meter or statistic on streaming data."""
        try:
            stat = _instantiate_with_defaults(stat_class, kwargs, defaults)

            values = []
            drifts = []
            warnings = []

            for x in data:
                stat.update(x)
                values.append(stat.get())
                drifts.append(getattr(stat, "drift_detected", False))
                warnings.append(getattr(stat, "warning_detected", False))

            return {
                "statistic": name,
                "values": values,
                "drift_detected": drifts,
                "warning_detected": warnings,
                "final_value": values[-1] if values else None,
                "parameters": _serialize_numpy({**defaults, **kwargs}),
            }
        except Exception as e:
            return {"error": str(e), "statistic": name}

    tool_ref: Any = stat_tool
    tool_ref.__signature__ = sig
    stat_tool.__doc__ = f"""Run PySAD {name} drift meter/statistic.

Parameters:
{json.dumps(param_info, indent=2)}

Args:
    data: Input data as list of scalar values.

Returns:
    Dictionary with tracked values and drift/warning flags.
"""

    mcp.tool(name=f"pysad_{name.lower()}", description=f"PySAD {name} drift meter/statistic")(
        stat_tool
    )


def register_detector_tools(mcp: MCPServer) -> None:
    """Register all PySAD detectors as MCP tools."""
    for name in MODEL_NAMES:
        # Skip base classes and utilities
        if name in {"BaseModel", "StreamPipeline", "ModelEnsemble"}:
            continue
        if name.startswith("_"):
            continue
        with contextlib.suppress(Exception):
            model_class = _get_model_class(name)
            _create_detector_tool(mcp, name, model_class, _default_kwargs(model_class))


def register_statistic_tools(mcp: MCPServer) -> None:
    """Register all PySAD statistics/drift meters as MCP tools."""
    for name in STAT_NAMES:
        if name.startswith("_"):
            continue
        with contextlib.suppress(Exception):
            stat_class = _get_stat_class(name)
            _create_stat_tool(mcp, name, stat_class, _default_kwargs(stat_class))


def register_explainability_tools(mcp: MCPServer) -> None:
    """Register explainability tools for detectors with explain_partial."""

    def explain_tool(
        detector_name: str,
        data: list[list[float]] | list[float],
        detector_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explain anomaly scores using detector's explain_partial method.

        Args:
            detector_name: Name of the detector (e.g., "OnlineIsolationForest", "LODA", "HalfSpaceTrees").
            data: Input data as list of feature vectors or single vector.
            detector_kwargs: Optional parameters for detector initialization.

        Returns:
            Dictionary with explanations (SHAP values or feature attributions) per instance.
        """
        try:
            model_class = _get_model_class(detector_name)
            defaults = _default_kwargs(model_class)
            kwargs = detector_kwargs or {}
            detector = _instantiate_with_defaults(model_class, kwargs, defaults)

            X = np.array(data, dtype=np.float64)
            if X.ndim == 1:
                X = X.reshape(1, -1)

            # Fit on all data first
            for x in X:
                detector.fit_partial(x)

            # Then explain each instance
            explanations = []
            for x in X:
                if hasattr(detector, "explain_partial"):
                    expl = detector.explain_partial(x)
                    explanations.append(_serialize_numpy(expl))
                else:
                    explanations.append(None)

            return {
                "detector": detector_name,
                "explanations": explanations,
                "num_instances": len(explanations),
                "has_explain": all(e is not None for e in explanations),
            }
        except Exception as e:
            return {"error": str(e), "detector": detector_name}

    mcp.tool(
        name="pysad_explain", description="Explain anomaly score using SHAP or feature attribution"
    )(explain_tool)


def _build_stream_calibrator(
    calibrator_name: str | None,
    calibrator_kwargs: dict[str, Any] | None,
) -> Any:
    """Instantiate an optional probability calibrator by name."""
    if not calibrator_name:
        return None
    import pysad.transform.probability_calibration as calibration

    if calibrator_name not in calibration.__all__:
        return None
    return getattr(calibration, calibrator_name)(**(calibrator_kwargs or {}))


def _execute_stream_pipeline(
    detector_name: str,
    data: list[list[float]] | list[float],
    calibrator_name: str | None,
    detector_kwargs: dict[str, Any] | None,
    calibrator_kwargs: dict[str, Any] | None,
    threshold: float,
) -> dict[str, Any]:
    """Run a streaming detector and optional calibrator over ``data``."""
    try:
        model_class = _get_model_class(detector_name)
        det_defaults = _default_kwargs(model_class)
        detector = _instantiate_with_defaults(model_class, detector_kwargs or {}, det_defaults)

        X = np.array(data, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        calibrator = _build_stream_calibrator(calibrator_name, calibrator_kwargs)
        results = []
        for x in X:
            score = detector.fit_score_partial(x)
            result = {"raw_score": float(score), "features": x.tolist()}

            if calibrator:
                calibrated = calibrator.fit_transform_partial(score)
                result["calibrated_score"] = float(calibrated)
                result["alert"] = calibrated > threshold

            results.append(result)

        return {
            "detector": detector_name,
            "calibrator": calibrator_name,
            "threshold": threshold,
            "results": results,
            "num_alerts": sum(1 for r in results if r.get("alert", False)),
        }
    except Exception as e:
        return {"error": str(e), "detector": detector_name}


def register_stream_tool(mcp: MCPServer) -> None:
    """Register a tool for running a full streaming pipeline."""

    def stream_tool(
        detector_name: str,
        data: list[list[float]] | list[float],
        calibrator_name: str | None = None,
        detector_kwargs: dict[str, Any] | None = None,
        calibrator_kwargs: dict[str, Any] | None = None,
        threshold: float = 0.95,
    ) -> dict[str, Any]:
        """Run a complete streaming anomaly detection pipeline with optional calibration.

        Args:
            detector_name: Name of the detector (e.g., "LODA", "HalfSpaceTrees").
            data: Input data as list of feature vectors.
            calibrator_name: Optional calibrator name (e.g., "ConformalProbabilityCalibrator", "SPOTProbabilityCalibrator").
            detector_kwargs: Optional detector parameters.
            calibrator_kwargs: Optional calibrator parameters.
            threshold: Alert threshold for calibrated scores (default 0.95).

        Returns:
            Dictionary with raw scores, calibrated scores, alerts, and metadata.
        """
        return _execute_stream_pipeline(
            detector_name=detector_name,
            data=data,
            calibrator_name=calibrator_name,
            detector_kwargs=detector_kwargs,
            calibrator_kwargs=calibrator_kwargs,
            threshold=threshold,
        )

    mcp.tool(name="pysad_stream", description="Run a streaming anomaly detection pipeline")(
        stream_tool
    )


def register_all_tools(mcp: MCPServer) -> None:
    """Register all PySAD tools with the MCP server."""
    register_detector_tools(mcp)
    register_statistic_tools(mcp)
    register_explainability_tools(mcp)
    register_stream_tool(mcp)
