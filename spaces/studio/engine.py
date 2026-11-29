"""Zero-maintenance evaluation, explainability, and drift engine for PySAD Studio."""

from __future__ import annotations

import csv
import inspect
import io
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

import pysad
import pysad.models
import pysad.statistics
import pysad.transform.probability_calibration as prob_cal
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric
from pysad.models import DriftAdaptiveDetector
from pysad.utils import Data, get_minmax_array

SPACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPACE_DIR.parents[1] if len(SPACE_DIR.parents) > 1 else SPACE_DIR

STREAM_SYNTHETIC = "Synthetic Drift + Spikes (4 sensors)"
STREAM_NYC_TAXI = "NYC Taxi Demand (NAB, univariate)"
STREAM_ARRHYTHMIA = "Arrhythmia (ODDS, 274 features)"
STREAM_CREDITCARD = "ULB Credit Card Fraud (30 features)"
STREAM_GRAPH_EDGES = "Synthetic Graph Edge Stream (for MIDAS)"
STREAM_CSV = "Upload CSV"
STREAM_CHOICES = [
    STREAM_SYNTHETIC,
    STREAM_NYC_TAXI,
    STREAM_ARRHYTHMIA,
    STREAM_CREDITCARD,
    STREAM_GRAPH_EDGES,
    STREAM_CSV,
]
DEFAULT_DETECTORS = ["LocalOutlierProbability", "RSHash", "LODA"]
_LABEL_COLUMN_NAMES = {"label", "labels", "anomaly", "is_anomaly", "class", "target", "y"}


def _benchmark_rank_map() -> dict[str, int]:
    """Read ODDS benchmark ranks from staged data/summary.csv or benchmarks/results/summary.csv."""
    for candidate in (
        SPACE_DIR / "data" / "summary.csv",
        REPO_ROOT / "benchmarks" / "results" / "summary.csv",
    ):
        if not candidate.is_file():
            continue
        ranks: dict[str, int] = {}
        with candidate.open(encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f), start=1):
                raw = row.get("Detector", "")
                if "~pysad.models." in raw:
                    name = raw.split("~pysad.models.")[-1].rstrip("`").strip()
                    ranks[name] = idx
        return ranks
    return {}


def discover_detectors() -> list[str]:
    """Auto-discover all streaming detectors from `pysad.models.__all__`, sorted by rank."""
    ranks = _benchmark_rank_map()
    names: list[str] = []
    for name in getattr(pysad.models, "__all__", ()):
        cls = getattr(pysad.models, name, None)
        if cls is None or not getattr(cls, "_is_detector", True):
            continue
        req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
        if "semantic_anchors" in req:
            continue
        names.append(name)
    return sorted(names, key=lambda n: (ranks.get(n, 999), n))


def discover_calibrators() -> list[str]:
    """Auto-discover all probability calibrators from `pysad.transform.probability_calibration.__all__`."""
    return list(getattr(prob_cal, "__all__", ()))


def discover_drift_meters() -> list[str]:
    """Auto-discover all drift monitors from `pysad.statistics.__all__`."""
    meters: list[str] = []
    for name in getattr(pysad.statistics, "__all__", ()):
        cls = getattr(pysad.statistics, name, None)
        if cls is None:
            continue
        if cls.__module__ == "pysad.statistics.drift" or hasattr(cls, "drift_detected"):
            meters.append(name)
    return sorted(meters)


def discover_explainable_detectors() -> list[str]:
    """Auto-discover all detectors implementing `explain_partial`."""
    out: list[str] = []
    for name in discover_detectors():
        cls = getattr(pysad.models, name, None)
        if cls is not None and hasattr(cls, "explain_partial"):
            out.append(name)
    return out


ALL_DETECTORS = discover_detectors()
ALL_CALIBRATORS = discover_calibrators()
ALL_DRIFT_METERS = discover_drift_meters()
EXPLAINABLE_DETECTORS = discover_explainable_detectors()


@dataclass(frozen=True)
class StreamData:
    """Loaded streaming dataset ready for evaluation."""

    name: str
    description: str
    X: np.ndarray
    y: np.ndarray | None
    feature_names: list[str]
    timestamps: list[str] | None
    seasonal_period: int

    @property
    def num_points(self) -> int:
        return int(self.X.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.X.shape[1])


@dataclass(frozen=True)
class DetectorTrace:
    """Prequential evaluation metrics and score trace for one detector."""

    name: str
    display_name: str
    raw_scores: np.ndarray
    calibrated_scores: np.ndarray
    alerts: np.ndarray
    us_per_point: float
    points_per_second: float
    auroc: float | None
    aupr: float | None
    precision: float | None
    recall: float | None
    injected_caught: int
    injected_total: int


@dataclass(frozen=True)
class StudioResult:
    """Complete comparison result returned to Gradio UI."""

    stream: StreamData
    injected_mask: np.ndarray
    warmup: int
    threshold: float
    calibrator_name: str
    traces: list[DetectorTrace]
    pipeline_code: str
    status_note: str


def _find_local_data_dir(rel_path: str) -> str | None:
    for candidate in (SPACE_DIR / "data", REPO_ROOT / "examples" / "data"):
        if (candidate / rel_path).is_file():
            return str(candidate)
    return None


def make_synthetic_drift_stream(num_points: int = 1200, seed: int = 42) -> StreamData:
    """Generate a 4-sensor synthetic stream with concept drift and labeled anomalies."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    cycle = np.sin(2.0 * np.pi * t / 48.0)
    drift_start = int(0.52 * n)
    ramp = np.clip((t - drift_start) / max(30.0, 0.08 * n), 0.0, 1.0)

    s1 = 1.0 + 0.65 * cycle + 1.1 * ramp + rng.normal(0.0, 0.22, n)
    s2 = 0.50 * np.cos(2.0 * np.pi * t / 48.0) - 0.8 * ramp + rng.normal(0.0, 0.22, n)
    s3 = -0.5 + 0.45 * np.sin(2.0 * np.pi * t / 24.0 + 0.7) + 0.9 * ramp + rng.normal(0.0, 0.20, n)
    s4 = 0.4 + 0.35 * np.sin(2.0 * np.pi * t / 72.0) + rng.normal(0.0, 0.22, n)
    X = np.column_stack([s1, s2, s3, s4])
    y = np.zeros(n, dtype=int)

    for idx, feat, delta in (
        (int(0.24 * n), 0, 4.8),
        (int(0.69 * n), 2, -4.6),
    ):
        X[idx, feat] += delta
        y[idx] = 1
    p_start = int(0.39 * n)
    X[p_start : min(n, p_start + 5), 1] += 3.6
    y[p_start : min(n, p_start + 5)] = 1

    return StreamData(
        name=STREAM_SYNTHETIC,
        description=f"4 synthetic sensors, {n} steps, drift near step {drift_start}, {int(y.sum())} anomalies.",
        X=X,
        y=y,
        feature_names=["sensor_1", "sensor_2", "sensor_3", "sensor_4"],
        timestamps=None,
        seasonal_period=48,
    )


def make_synthetic_edge_stream(num_points: int = 1000, seed: int = 42) -> StreamData:
    """Generate a synthetic dynamic graph edge stream `[src, dst]` with attack bursts."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    src = rng.integers(0, 40, size=n)
    dst = rng.integers(0, 40, size=n)
    y = np.zeros(n, dtype=int)
    burst = int(0.65 * n)
    src[burst : burst + 25] = 0
    dst[burst : burst + 25] = 1
    y[burst : burst + 25] = 1
    X = np.column_stack([src, dst]).astype(np.float64)
    return StreamData(
        name=STREAM_GRAPH_EDGES,
        description=f"Dynamic graph edge stream [src, dst], {n} edges, 25-edge burst at step {burst}.",
        X=X,
        y=y,
        feature_names=["src_node", "dst_node"],
        timestamps=None,
        seasonal_period=24,
    )


@lru_cache(maxsize=1)
def _load_full_nyc_taxi() -> tuple[np.ndarray, np.ndarray, list[str]]:
    local_dir = _find_local_data_dir("nab/realKnownCause/nyc_taxi.csv")
    loader = Data(local_dir) if local_dir is not None else Data()
    raw, y = loader.get_data(
        "nab/realKnownCause/nyc_taxi.csv", download=(local_dir is None), timestamps=True
    )
    ts = [datetime.fromtimestamp(float(v), tz=UTC).strftime("%Y-%m-%d %H:%M") for v in raw[:, 0]]
    return raw[:, 1:2].astype(np.float64), y.astype(int), ts


@lru_cache(maxsize=1)
def _load_full_arrhythmia() -> tuple[np.ndarray, np.ndarray]:
    local_dir = _find_local_data_dir("arrhythmia.mat")
    loader = Data(local_dir) if local_dir is not None else Data()
    X, y = loader.get_data("arrhythmia.mat", download=(local_dir is None))
    return X.astype(np.float64), y.astype(int)


@lru_cache(maxsize=1)
def _load_full_creditcard() -> tuple[np.ndarray, np.ndarray]:
    X, y = Data().get_data("creditcard/creditcard.arff", download=True)
    return X.astype(np.float64), y.astype(int)


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _parse_csv_rows(csv_input: str | bytes, max_points: int) -> tuple[list[str], list[list[str]]]:
    raw_text = (
        csv_input.decode("utf-8", errors="replace") if isinstance(csv_input, bytes) else csv_input
    )
    rows = [row for row in csv.reader(io.StringIO(raw_text)) if any(cell.strip() for cell in row)]
    if len(rows) < 10:
        raise ValueError("Uploaded CSV must contain at least 10 non-empty data rows.")
    first = [c.strip() for c in rows[0]]
    has_header = any(c != "" and not _is_float(c) for c in first)
    headers = (
        [c or f"feature_{i}" for i, c in enumerate(first)]
        if has_header
        else [f"feature_{i}" for i in range(len(first))]
    )
    data_rows = (rows[1:] if has_header else rows)[: int(max(10, max_points))]
    return headers, data_rows


def _detect_csv_columns(
    headers: list[str], data_rows: list[list[str]]
) -> tuple[list[int], int | None]:
    numeric_cols: list[int] = []
    label_col: int | None = None
    for idx, name in enumerate(headers):
        vals = [r[idx].strip() if idx < len(r) else "" for r in data_rows]
        if sum(1 for v in vals if v != "" and _is_float(v)) < max(1, len(data_rows) // 2):
            continue
        if name.lower() in _LABEL_COLUMN_NAMES and label_col is None:
            parsed = [float(v) for v in vals if v != "" and _is_float(v)]
            if set(parsed) <= {0.0, 1.0}:
                label_col = idx
                continue
        numeric_cols.append(idx)
    if not numeric_cols:
        raise ValueError("Uploaded CSV has no numeric feature columns.")
    return numeric_cols, label_col


def _extract_csv_arrays(
    data_rows: list[list[str]],
    numeric_cols: list[int],
    label_col: int | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    X = np.empty((len(data_rows), len(numeric_cols)), dtype=np.float64)
    for out_j, col_idx in enumerate(numeric_cols):
        last_val = 0.0
        for row_i, row in enumerate(data_rows):
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            val = float(cell) if cell != "" and _is_float(cell) else last_val
            last_val = val
            X[row_i, out_j] = val

    y = None
    if label_col is not None:
        y = np.array(
            [
                int(float(r[label_col].strip()))
                if label_col < len(r) and _is_float(r[label_col].strip())
                else 0
                for r in data_rows
            ],
            dtype=int,
        )
    return X, y


def parse_csv_stream(csv_input: str | bytes, max_points: int = 2500) -> StreamData:
    """Parse uploaded CSV bytes into numeric features and optional label column."""
    headers, data_rows = _parse_csv_rows(csv_input, max_points)
    numeric_cols, label_col = _detect_csv_columns(headers, data_rows)
    X, y = _extract_csv_arrays(data_rows, numeric_cols, label_col)
    return StreamData(
        name="Uploaded CSV",
        description=f"Uploaded CSV stream: {len(X)} rows, {len(numeric_cols)} features.",
        X=X,
        y=y,
        feature_names=[headers[i] for i in numeric_cols],
        timestamps=None,
        seasonal_period=24,
    )


def _load_nyc_taxi_stream(max_points: int) -> StreamData:
    X_full, y_full, ts_full = _load_full_nyc_taxi()
    n = min(int(max(300, max_points)), len(X_full))
    anom = np.flatnonzero(y_full == 1)
    start = max(0, min(int(anom[0]) - min(450, n // 3), len(X_full) - n)) if len(anom) else 0
    return StreamData(
        name=STREAM_NYC_TAXI,
        description=f"NYC Taxi passenger counts: {n} steps ({ts_full[start]} to {ts_full[start + n - 1]}).",
        X=X_full[start : start + n].copy(),
        y=y_full[start : start + n].copy(),
        feature_names=["passengers"],
        timestamps=ts_full[start : start + n],
        seasonal_period=48,
    )


def _load_arrhythmia_stream(max_points: int) -> StreamData:
    X_full, y_full = _load_full_arrhythmia()
    n = min(int(max(300, max_points)), len(X_full))
    return StreamData(
        name=STREAM_ARRHYTHMIA,
        description=f"ODDS Arrhythmia: {n} steps, {X_full.shape[1]} features.",
        X=X_full[:n].copy(),
        y=y_full[:n].copy(),
        feature_names=[f"attr_{i + 1}" for i in range(X_full.shape[1])],
        timestamps=None,
        seasonal_period=24,
    )


def _load_creditcard_stream(max_points: int) -> StreamData:
    X_full, y_full = _load_full_creditcard()
    n = min(int(max(300, max_points)), len(X_full))
    frauds = np.flatnonzero(y_full == 1)
    start = (
        max(0, min(int(frauds[min(2, len(frauds) - 1)]) - min(450, n // 3), len(X_full) - n))
        if len(frauds)
        else 0
    )
    return StreamData(
        name=STREAM_CREDITCARD,
        description=f"ULB Credit Card Fraud slice: {n} transactions, 30 features.",
        X=X_full[start : start + n].copy(),
        y=y_full[start : start + n].copy(),
        feature_names=["Time", *[f"V{i}" for i in range(1, 29)], "Amount"],
        timestamps=None,
        seasonal_period=24,
    )


def load_stream(
    stream_name: str, max_points: int = 1200, csv_data: bytes | str | None = None
) -> StreamData:
    """Load the requested preset stream or uploaded CSV."""
    loaders = {
        STREAM_SYNTHETIC: lambda: make_synthetic_drift_stream(num_points=max_points),
        STREAM_GRAPH_EDGES: lambda: make_synthetic_edge_stream(num_points=max_points),
        STREAM_NYC_TAXI: lambda: _load_nyc_taxi_stream(max_points),
        STREAM_ARRHYTHMIA: lambda: _load_arrhythmia_stream(max_points),
        STREAM_CREDITCARD: lambda: _load_creditcard_stream(max_points),
    }
    loader = loaders.get(stream_name)
    if loader is not None:
        return loader()
    if stream_name == STREAM_CSV:
        if csv_data is None:
            raise ValueError("Upload a CSV file to run in 'Upload CSV' mode.")
        return parse_csv_stream(csv_data, max_points=max_points)
    raise ValueError(f"Unknown stream choice: {stream_name!r}")


def _build_detector_kwargs(
    name: str,
    cls: Any,
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    feat_idx: int | None,
    mins_pad: np.ndarray,
    maxes_pad: np.ndarray,
) -> dict[str, Any]:
    req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
    sig = inspect.signature(cls.__init__)
    defaults: dict[str, Any] = {
        "feature_mins": mins_pad,
        "feature_maxes": maxes_pad,
        "min_val": float(mins_pad.min()),
        "max_val": float(maxes_pad.max()),
        "initial_X": X[: min(len(X), max(15, min(60, warmup)))],
        "input_shape": int(X.shape[1]) if feat_idx is None else 1,
        "probationary_period": max(50, min(warmup, len(X) // 3)),
        "window_length": min(24, max(8, len(X) // 12)),
        "subsequence_length": 10,
    }
    kwargs: dict[str, Any] = {k: v for k, v in defaults.items() if k in req}
    if "period" in req or "period" in sig.parameters:
        kwargs["period"] = max(4, min(seasonal_period, max(4, len(X) // 6)))
    if "window_size" in sig.parameters and name in ("SeasonalESD", "SeasonalHybridESD"):
        p = kwargs["period"]
        kwargs["window_size"] = min(len(X) - 1, max(2 * p + 2, 4 * p))
    elif "window_size" in req:
        kwargs["window_size"] = min(200, max(50, warmup))
    if name == "SAND" and "batch_size" in sig.parameters:
        kwargs["batch_size"] = min(256, max(32, warmup))
    if name == "MStream" and "log_transform" in sig.parameters and float(X.min()) <= -1.0:
        kwargs["log_transform"] = False
    if "random_state" in sig.parameters:
        kwargs["random_state"] = 0
    return kwargs


def _build_detector(
    name: str,
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    primary_feature_idx: int,
) -> tuple[BaseModel, str, int | None]:
    cls = getattr(pysad.models, name, None)
    if cls is None or not getattr(cls, "_is_detector", True):
        raise ValueError(f"Unsupported detector: {name!r}")

    kind = cls._effective_input_kind()
    if kind == "edge" and X.shape[1] < 2:
        raise ValueError(f"{name} requires 2-column [src, dst] edge inputs.")
    feat_idx: int | None = None
    if kind in ("univariate", "timestamped"):
        feat_idx = 0 if X.shape[1] == 1 else primary_feature_idx

    prefix = X[: max(10, warmup)]
    prefix_1d = prefix[:, feat_idx : feat_idx + 1] if feat_idx is not None else prefix
    mins, maxes = get_minmax_array(prefix_1d)
    span = np.where(maxes > mins, maxes - mins, 1.0)
    mins_pad, maxes_pad = mins - 0.1 * span, maxes + 0.1 * span
    kwargs = _build_detector_kwargs(
        name, cls, X, warmup, seasonal_period, feat_idx, mins_pad, maxes_pad
    )
    return cls(**kwargs), name, feat_idx


def _build_calibrator(
    name: str, calibrator_window: int, threshold: float, warmup: int, num_points: int
) -> BasePostprocessor:
    cls = getattr(prob_cal, name, None)
    if cls is None or not issubclass(cls, BasePostprocessor):
        raise ValueError(f"Unsupported calibrator: {name!r}")
    if name == "SPOTProbabilityCalibrator":
        level = min(0.95, max(0.80, threshold - 0.02))
        q = max(1e-4, min(1.0 - level - 1e-4, 1.0 - threshold))
        num_init = min(max(60, warmup), max(60, num_points // 3))
        return cls(q=float(q), num_init=int(num_init), level=float(level), depth=0, max_peaks=500)
    sig = inspect.signature(cls.__init__)
    kw: dict[str, Any] = {}
    if "window_size" in sig.parameters:
        kw["window_size"] = int(max(20, calibrator_window))
    return cls(**kw)


def _format_input(cls_kind: str, x: np.ndarray, step: int, feat_idx: int | None) -> np.ndarray:
    if cls_kind == "edge":
        return x[:2]
    if feat_idx is None:
        return x
    if cls_kind == "timestamped":
        return np.array([float(step * 1800), float(x[feat_idx])], dtype=np.float64)
    return x[feat_idx : feat_idx + 1]


def _detector_init_args(cls: type, warmup: int) -> list[str]:
    req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
    sig = inspect.signature(cls.__init__)
    param_templates = (
        ("feature_mins", lambda: f"feature_mins=X[:{warmup}].min(axis=0)"),
        ("feature_maxes", lambda: f"feature_maxes=X[:{warmup}].max(axis=0)"),
        ("min_val", lambda: f"min_val=float(X[:{warmup}].min())"),
        ("max_val", lambda: f"max_val=float(X[:{warmup}].max())"),
        ("initial_X", lambda: f"initial_X=X[:{min(60, warmup)}]"),
        ("input_shape", lambda: "input_shape=X.shape[1]"),
        ("period", lambda: "period=24"),
        ("probationary_period", lambda: f"probationary_period={max(50, warmup)}"),
        ("window_length", lambda: "window_length=24"),
        ("subsequence_length", lambda: "subsequence_length=10"),
    )
    args = [
        render()
        for name, render in param_templates
        if name in req or (name == "period" and name in sig.parameters)
    ]
    if "random_state" in sig.parameters:
        args.append("random_state=0")
    return args


def _calibrator_expr(calibrator_name: str, calibrator_window: int) -> str:
    cal_cls = getattr(prob_cal, calibrator_name)
    if calibrator_name == "SPOTProbabilityCalibrator":
        return "SPOTProbabilityCalibrator(q=0.015, num_init=200, level=0.95)"
    if "window_size" in inspect.signature(cal_cls.__init__).parameters:
        return f"{calibrator_name}(window_size={int(calibrator_window)})"
    return f"{calibrator_name}()"


def generate_pipeline_code(
    detector_name: str, calibrator_name: str, threshold: float, calibrator_window: int, warmup: int
) -> str:
    """Generate reproducible Python `|` pipeline code for any PySAD detector and calibrator."""
    cls = getattr(pysad.models, detector_name)
    args = _detector_init_args(cls, warmup)
    cal_expr = _calibrator_expr(calibrator_name, calibrator_window)
    explain = (
        "\n        top = pipeline.model.explain_partial(x).argsort()[::-1][:3]"
        if hasattr(cls, "explain_partial")
        else ""
    )
    return "\n".join(
        [
            "import numpy as np",
            f"from pysad.models import {detector_name}",
            f"from pysad.transform.probability_calibration import {calibrator_name}",
            "from pysad.utils import ArrayStreamer",
            "",
            "X = np.random.default_rng(42).normal(size=(1200, 4))",
            f"pipeline = {detector_name}({', '.join(args)}) | {cal_expr}",
            "alerts = []",
            "",
            "for t, x in enumerate(ArrayStreamer().iter(X)):",
            "    score = pipeline.fit_score_partial(x)",
            f"    if t >= {warmup} and score >= {threshold:.3f}:",
            f"        alerts.append(t){explain}",
        ]
    )


def _inject_anomalies(
    base: StreamData, injected: list[dict[str, Any]] | None
) -> tuple[StreamData, np.ndarray]:
    X = base.X.copy()
    y = base.y.copy() if base.y is not None else np.zeros(len(X), dtype=int)
    has_labels = base.y is not None
    injected_mask = np.zeros(len(X), dtype=bool)
    scales = np.where(np.std(X, axis=0) > 1e-8, np.std(X, axis=0), 1.0)
    for item in injected or []:
        idx, fidx, sigma = (
            int(item["index"]),
            int(item["feature_idx"]),
            float(item["magnitude_sigma"]),
        )
        if 0 <= idx < len(X) and 0 <= fidx < X.shape[1]:
            X[idx, fidx] += sigma * float(scales[fidx])
            y[idx] = 1
            injected_mask[idx] = True
            has_labels = True
    stream = StreamData(
        name=base.name,
        description=base.description,
        X=X,
        y=y if has_labels else None,
        feature_names=base.feature_names,
        timestamps=base.timestamps,
        seasonal_period=base.seasonal_period,
    )
    return stream, injected_mask


def _run_studio_detector(
    det_name: str,
    stream: StreamData,
    injected_mask: np.ndarray,
    calibrator_name: str,
    threshold: float,
    calibrator_window: int,
    warmup: int,
    primary_idx: int,
) -> DetectorTrace:
    n = stream.num_points
    model, display_name, uni_idx = _build_detector(
        det_name, stream.X, warmup, stream.seasonal_period, primary_idx
    )
    calibrator = _build_calibrator(calibrator_name, calibrator_window, threshold, warmup, n)
    kind = model._effective_input_kind()
    if uni_idx is not None and stream.num_features > 1:
        display_name = f"{display_name} ({stream.feature_names[uni_idx]})"

    raw_scores = np.empty(n, dtype=np.float64)
    cal_scores = np.empty(n, dtype=np.float64)
    elapsed = 0.0
    for t in range(n):
        x_in = _format_input(kind, stream.X[t], t, uni_idx)
        t0 = time.perf_counter()
        raw = float(model.fit_score_partial(x_in))
        elapsed += time.perf_counter() - t0
        raw_scores[t] = raw
        cal_scores[t] = float(calibrator.fit_transform_partial(raw))

    alerts = (np.arange(n) >= warmup) & (cal_scores >= threshold)
    inj_idx = np.flatnonzero(injected_mask)
    inj_total = int(len(inj_idx))
    inj_caught = int(alerts[inj_idx].sum()) if inj_total else 0

    auroc = aupr = prec = rec = None
    if stream.y is not None and warmup < n and len(np.unique(stream.y[warmup:])) >= 2:
        m1, m2, m3, m4 = AUROCMetric(), AUPRMetric(), PrecisionMetric(), RecallMetric()
        m1.update_batch(stream.y[warmup:], raw_scores[warmup:])
        m2.update_batch(stream.y[warmup:], raw_scores[warmup:])
        m3.update_batch(stream.y[warmup:], alerts[warmup:])
        m4.update_batch(stream.y[warmup:], alerts[warmup:])
        auroc, aupr, prec, rec = m1.get(), m2.get(), m3.get(), m4.get()

    return DetectorTrace(
        name=det_name,
        display_name=display_name,
        raw_scores=raw_scores,
        calibrated_scores=cal_scores,
        alerts=alerts,
        us_per_point=(elapsed / max(1, n)) * 1e6,
        points_per_second=n / max(elapsed, 1e-9),
        auroc=auroc,
        aupr=aupr,
        precision=prec,
        recall=rec,
        injected_caught=inj_caught,
        injected_total=inj_total,
    )


def run_comparison(
    stream_name: str,
    detectors: list[str],
    calibrator_name: str = "ConformalProbabilityCalibrator",
    threshold: float = 0.985,
    calibrator_window: int = 350,
    max_points: int = 1200,
    csv_data: bytes | str | None = None,
    injected: list[dict[str, Any]] | None = None,
    primary_feature_name: str | None = None,
) -> StudioResult:
    """Run 1 to 3 PySAD detectors side by side on the selected stream."""
    selected = [d for d in detectors if d in ALL_DETECTORS][:3] or ["LocalOutlierProbability"]
    base = load_stream(stream_name, max_points=max_points, csv_data=csv_data)
    stream, injected_mask = _inject_anomalies(base, injected)

    n = stream.num_points
    warmup = min(max(60, n // 6), max(60, n - 40))
    primary_idx = (
        stream.feature_names.index(primary_feature_name)
        if primary_feature_name in stream.feature_names
        else 0
    )
    traces = [
        _run_studio_detector(
            det_name,
            stream,
            injected_mask,
            calibrator_name,
            threshold,
            calibrator_window,
            warmup,
            primary_idx,
        )
        for det_name in selected
    ]

    code = generate_pipeline_code(
        selected[0], calibrator_name, threshold, calibrator_window, warmup
    )
    note = f"{stream.description} PySAD {pysad.__version__}. Warm-up: first {warmup} steps."
    return StudioResult(
        stream=stream,
        injected_mask=injected_mask,
        warmup=warmup,
        threshold=threshold,
        calibrator_name=calibrator_name,
        traces=traces,
        pipeline_code=code,
        status_note=note,
    )


def run_explainability(
    detector_name: str = "LODA",
    stream_name: str = STREAM_SYNTHETIC,
    inspect_step: int = 288,
    max_points: int = 800,
) -> dict[str, Any]:
    """Compute per-feature attribution using any `explain_partial`-capable detector."""
    stream = load_stream(stream_name, max_points=max_points)
    if stream.num_features < 2:
        raise ValueError(
            "Feature attribution requires a multivariate stream (at least 2 features)."
        )
    step = int(np.clip(inspect_step, 50, stream.num_points - 1))
    model, _, _ = _build_detector(
        detector_name,
        stream.X,
        warmup=min(100, step),
        seasonal_period=stream.seasonal_period,
        primary_feature_idx=0,
    )
    for t in range(step):
        model.fit_partial(stream.X[t])
    raw_score = float(model.score_partial(stream.X[step]))
    contrib = np.nan_to_num(
        np.asarray(model.explain_partial(stream.X[step]), dtype=np.float64), nan=0.0
    )
    order = np.argsort(contrib)[-15:]
    return {
        "detector": detector_name,
        "step": step,
        "raw_score": raw_score,
        "feature_names": [stream.feature_names[int(i)] for i in order],
        "contributions": [float(contrib[int(i)]) for i in order],
        "top_feature": stream.feature_names[int(order[-1])],
    }


def _run_page_hinkley_drift(
    stream: StreamData,
    static_det: BaseModel,
    make_base: Any,
    meter_cls: Any,
    base_detector_name: str,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    static_scores = np.empty(stream.num_points, dtype=np.float64)
    adaptive_scores = np.empty(stream.num_points, dtype=np.float64)
    drift_steps: list[int] = []
    adaptive_det = DriftAdaptiveDetector(
        model_factory=make_base,
        drift_meter=meter_cls(),
        threshold=15.0,
    )
    for t in range(stream.num_points):
        static_scores[t] = float(static_det.fit_score_partial(stream.X[t]))
        adaptive_scores[t] = float(adaptive_det.fit_score_partial(stream.X[t]))
        if adaptive_det.drift_detected_:
            drift_steps.append(t)
    code_lines = [
        f"from pysad.models import {base_detector_name}, DriftAdaptiveDetector",
        "from pysad.statistics import PageHinkleyMeter",
        "",
        f"detector = DriftAdaptiveDetector(model_factory=lambda: {base_detector_name}(random_state=0), drift_meter=PageHinkleyMeter(), threshold=15.0)",
    ]
    return static_scores, adaptive_scores, drift_steps, code_lines


def _run_generic_meter_drift(
    stream: StreamData,
    static_det: BaseModel,
    make_base: Any,
    meter_cls: Any,
    meter_name: str,
    base_detector_name: str,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    binary_meters = {
        "DDMMeter",
        "EDDMMeter",
        "FHDDMMeter",
        "FHDDMSAddMeter",
        "FHDDMSMeter",
        "HDDMAMeter",
        "HDDMWMeter",
    }
    static_scores = np.empty(stream.num_points, dtype=np.float64)
    adaptive_scores = np.empty(stream.num_points, dtype=np.float64)
    drift_steps: list[int] = []
    meter = meter_cls()
    adaptive_model = make_base()
    recent_scores: list[float] = []
    for t in range(stream.num_points):
        static_scores[t] = float(static_det.fit_score_partial(stream.X[t]))
        score = float(adaptive_model.fit_score_partial(stream.X[t]))
        adaptive_scores[t] = score
        recent_scores.append(score)
        if len(recent_scores) > 200:
            recent_scores.pop(0)
        if meter_name in binary_meters:
            thresh = (
                float(np.quantile(recent_scores, 0.90)) if len(recent_scores) >= 20 else score + 1.0
            )
            meter.update(1.0 if score > thresh else 0.0)
        else:
            meter.update(score)
        if getattr(meter, "drift_detected", False):
            drift_steps.append(t)
            adaptive_model = make_base()
            meter = meter_cls()
    code_lines = [
        f"from pysad.models import {base_detector_name}",
        f"from pysad.statistics import {meter_name}",
        "",
        f"model = {base_detector_name}(random_state=0)",
        f"meter = {meter_name}()",
    ]
    return static_scores, adaptive_scores, drift_steps, code_lines


def run_drift_experiment(
    meter_name: str = "ADWINMeter",
    base_detector_name: str = "LODA",
    num_points: int = 1200,
) -> dict[str, Any]:
    """Compare a static detector against drift-triggered resets with a chosen drift meter."""
    stream = make_synthetic_drift_stream(num_points=num_points, seed=42)
    meter_cls = getattr(pysad.statistics, meter_name)

    def make_base() -> BaseModel:
        m, _, _ = _build_detector(
            base_detector_name, stream.X, warmup=120, seasonal_period=48, primary_feature_idx=0
        )
        return m

    static_det = make_base()
    if meter_name == "PageHinkleyMeter":
        static_scores, adaptive_scores, drift_steps, code_lines = _run_page_hinkley_drift(
            stream, static_det, make_base, meter_cls, base_detector_name
        )
    else:
        static_scores, adaptive_scores, drift_steps, code_lines = _run_generic_meter_drift(
            stream, static_det, make_base, meter_cls, meter_name, base_detector_name
        )

    warmup = 150
    m_static, m_adapt = AUROCMetric(), AUROCMetric()
    if stream.y is None:
        raise ValueError("Drift experiment stream must include ground-truth labels.")
    m_static.update_batch(stream.y[warmup:], static_scores[warmup:])
    m_adapt.update_batch(stream.y[warmup:], adaptive_scores[warmup:])

    return {
        "meter": meter_name,
        "base_detector": base_detector_name,
        "stream": stream,
        "static_scores": static_scores,
        "adaptive_scores": adaptive_scores,
        "drift_steps": drift_steps,
        "static_auroc": m_static.get(),
        "adaptive_auroc": m_adapt.get(),
        "code": "\n".join(code_lines),
    }


__all__ = [
    "ALL_CALIBRATORS",
    "ALL_DETECTORS",
    "ALL_DRIFT_METERS",
    "DEFAULT_DETECTORS",
    "EXPLAINABLE_DETECTORS",
    "STREAM_ARRHYTHMIA",
    "STREAM_CHOICES",
    "STREAM_CREDITCARD",
    "STREAM_CSV",
    "STREAM_GRAPH_EDGES",
    "STREAM_NYC_TAXI",
    "STREAM_SYNTHETIC",
    "StudioResult",
    "discover_calibrators",
    "discover_detectors",
    "discover_drift_meters",
    "discover_explainable_detectors",
    "generate_pipeline_code",
    "load_stream",
    "run_comparison",
    "run_drift_experiment",
    "run_explainability",
]
