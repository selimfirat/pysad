"""Core streaming evaluation, calibration, injection, and explanation engine for the playground."""

from __future__ import annotations

import csv
import inspect
import io
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

import pysad.models
import pysad.transform.probability_calibration as prob_cal
from pysad.core.base_model import BaseModel
from pysad.core.base_postprocessor import BasePostprocessor
from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric
from pysad.models import (
    KNNCAD,
    LODA,
    HalfSpaceTrees,
    LocalOutlierProbability,
    MedianAbsoluteDeviation,
    RobustRandomCutForest,
    RSHash,
    SeasonalHybridESD,
    SmartSifter,
    xStream,
)
from pysad.transform.probability_calibration import (
    ConformalProbabilityCalibrator,
    SPOTProbabilityCalibrator,
)
from pysad.utils import Data, get_minmax_array

SPACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPACE_DIR.parents[1] if len(SPACE_DIR.parents) > 1 else SPACE_DIR

STREAM_SYNTHETIC = "Synthetic Drift + Spikes (4 sensors)"
STREAM_NYC_TAXI = "NYC Taxi Demand (NAB, univariate)"
STREAM_ARRHYTHMIA = "Arrhythmia (ODDS, 274 features)"
STREAM_CREDITCARD = "ULB Credit Card Fraud (30 features)"
STREAM_CSV = "Upload CSV"
STREAM_CHOICES = [
    STREAM_SYNTHETIC,
    STREAM_NYC_TAXI,
    STREAM_ARRHYTHMIA,
    STREAM_CREDITCARD,
    STREAM_CSV,
]
BROWSER_STREAM_CHOICES = [
    STREAM_SYNTHETIC,
    STREAM_NYC_TAXI,
    STREAM_ARRHYTHMIA,
    STREAM_CSV,
]

CALIBRATOR_CONFORMAL = "Conformal (ConformalProbabilityCalibrator)"
CALIBRATOR_SPOT = "SPOT / EVT (SPOTProbabilityCalibrator)"
CALIBRATOR_CHOICES = [CALIBRATOR_CONFORMAL, CALIBRATOR_SPOT]

DETECTOR_CHOICES = [
    "LocalOutlierProbability",
    "RSHash",
    "LODA",
    "SmartSifter",
    "RobustRandomCutForest",
    "HalfSpaceTrees",
    "KNNCAD",
    "SeasonalHybridESD",
]


def discover_detectors() -> list[dict[str, Any]]:
    """Auto-discover all streaming detectors compatible with tabular/series playground streams."""
    items: list[dict[str, Any]] = []
    for name in getattr(pysad.models, "__all__", ()):
        cls = getattr(pysad.models, name, None)
        if cls is None or not getattr(cls, "_is_detector", True):
            continue
        kind = cls._effective_input_kind()
        if kind == "edge":
            continue
        req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
        if "semantic_anchors" in req:
            continue
        doc = inspect.getdoc(cls) or f"{name} streaming anomaly detector"
        items.append(
            {
                "name": name,
                "input_kind": kind,
                "has_explain": hasattr(cls, "explain_partial"),
                "summary": doc.splitlines()[0].rstrip("."),
            }
        )
    return items


def discover_calibrators() -> list[str]:
    """Auto-discover all probability calibrator classes exported by PySAD."""
    return list(getattr(prob_cal, "__all__", ()))


_DISCOVERED_DETECTORS = discover_detectors()
ALL_DETECTOR_CHOICES = [item["name"] for item in _DISCOVERED_DETECTORS]
_SUPPORTED_DETECTORS = (
    set(DETECTOR_CHOICES)
    | set(ALL_DETECTOR_CHOICES)
    | {
        "MedianAbsoluteDeviation",
        "xStream",
    }
)
DEFAULT_DETECTORS = ["LocalOutlierProbability", "RSHash", "LODA"]

_LABEL_COLUMN_NAMES = {"label", "labels", "anomaly", "is_anomaly", "class", "target", "y"}


@dataclass(frozen=True)
class StreamData:
    """Loaded streaming dataset ready for detector evaluation and plotting."""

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

    @property
    def is_univariate(self) -> bool:
        return self.num_features == 1


@dataclass(frozen=True)
class DetectorTrace:
    """Outputs and streaming evaluation metrics for one detector run."""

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
class ExplanationResult:
    """Feature attribution result at a selected stream position."""

    step: int
    feature_names: list[str]
    contributions: np.ndarray
    loda_raw_score: float
    note: str


@dataclass(frozen=True)
class PlaygroundResult:
    """Complete execution output rendered by the interactive UI."""

    stream: StreamData
    injected_mask: np.ndarray
    warmup: int
    threshold: float
    calibrator_name: str
    traces: list[DetectorTrace]
    explanation: ExplanationResult
    pipeline_code: str
    status_note: str


def make_synthetic_drift_stream(num_points: int = 1200, seed: int = 42) -> StreamData:
    """Generate a deterministic 4-sensor stream with concept drift and labeled anomalies."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)

    base_cycle = np.sin(2.0 * np.pi * t / 48.0)
    drift_start = int(0.52 * n)
    drift_ramp = np.clip((t - drift_start) / max(30.0, 0.08 * n), 0.0, 1.0)

    s1 = 1.0 + 0.65 * base_cycle + 1.1 * drift_ramp + rng.normal(0.0, 0.22, n)
    s2 = 0.0 + 0.50 * np.cos(2.0 * np.pi * t / 48.0) - 0.8 * drift_ramp + rng.normal(0.0, 0.22, n)
    s3 = (
        -0.5
        + 0.45 * np.sin(2.0 * np.pi * t / 24.0 + 0.7)
        + 0.9 * drift_ramp
        + rng.normal(0.0, 0.20, n)
    )
    s4 = 0.4 + 0.35 * np.sin(2.0 * np.pi * t / 72.0) + rng.normal(0.0, 0.22, n)

    X = np.column_stack([s1, s2, s3, s4])
    y = np.zeros(n, dtype=int)

    # Plant distinct anomaly shapes across different sensors before and after drift.
    spike_idx = int(0.24 * n)
    X[spike_idx, 0] += 4.8
    y[spike_idx] = 1

    plateau_start = int(0.39 * n)
    plateau_end = min(n, plateau_start + 5)
    X[plateau_start:plateau_end, 1] += 3.6
    y[plateau_start:plateau_end] = 1

    dip_idx = int(0.69 * n)
    X[dip_idx, 2] -= 4.6
    y[dip_idx] = 1

    burst_idx = min(n - 2, int(0.86 * n))
    X[burst_idx : burst_idx + 2, 0] += 4.0
    X[burst_idx : burst_idx + 2, 3] -= 4.2
    y[burst_idx : burst_idx + 2] = 1

    return StreamData(
        name=STREAM_SYNTHETIC,
        description=(
            f"4 synthetic sensors, {n} steps, regime shift near step {drift_start}, "
            f"{int(y.sum())} labeled anomalies."
        ),
        X=X,
        y=y,
        feature_names=["sensor_1", "sensor_2", "sensor_3", "sensor_4"],
        timestamps=None,
        seasonal_period=48,
    )


def _find_local_data_dir(rel_path: str) -> str | None:
    """Return a local directory containing bundled dataset `rel_path` if available."""
    for candidate in (SPACE_DIR / "data", REPO_ROOT / "examples" / "data"):
        if (candidate / rel_path).is_file():
            return str(candidate)
    return None


@lru_cache(maxsize=1)
def _load_full_nyc_taxi() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and cache the full NYC Taxi series with ISO timestamps."""
    local_dir = _find_local_data_dir("nab/realKnownCause/nyc_taxi.csv")
    loader = Data(local_dir) if local_dir is not None else Data()
    raw, y = loader.get_data(
        "nab/realKnownCause/nyc_taxi.csv",
        download=(local_dir is None),
        timestamps=True,
    )
    timestamps = [
        datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%d %H:%M") for ts in raw[:, 0]
    ]
    return raw[:, 1:2].astype(np.float64), y.astype(int), timestamps


def load_nyc_taxi_stream(max_points: int = 1500) -> StreamData:
    """Load a contiguous slice of NAB's NYC Taxi passenger stream covering real anomaly windows."""
    X_full, y_full, ts_full = _load_full_nyc_taxi()
    n = min(int(max(300, max_points)), len(X_full))

    anom_indices = np.flatnonzero(y_full == 1)
    start = 0
    if len(anom_indices) > 0 and n < len(X_full):
        first_anom = int(anom_indices[0])
        lead = min(450, n // 3)
        start = max(0, min(first_anom - lead, len(X_full) - n))

    end = start + n
    X_slice = X_full[start:end].copy()
    y_slice = y_full[start:end].copy()
    ts_slice = ts_full[start:end]

    return StreamData(
        name=STREAM_NYC_TAXI,
        description=(
            f"NYC Taxi 30-min passenger counts: {n} steps ({ts_slice[0]} to {ts_slice[-1]}), "
            f"{int(y_slice.sum())} points in NAB anomaly windows."
        ),
        X=X_slice,
        y=y_slice,
        feature_names=["passengers"],
        timestamps=ts_slice,
        seasonal_period=48,
    )


@lru_cache(maxsize=1)
def _load_full_arrhythmia() -> tuple[np.ndarray, np.ndarray]:
    """Load and cache the ODDS Arrhythmia benchmark dataset."""
    local_dir = _find_local_data_dir("arrhythmia.mat")
    loader = Data(local_dir) if local_dir is not None else Data()
    X, y = loader.get_data("arrhythmia.mat", download=(local_dir is None))
    return X.astype(np.float64), y.astype(int)


def load_arrhythmia_stream(max_points: int = 1500) -> StreamData:
    """Load the bundled ODDS Arrhythmia stream (up to 452 instances x 274 features)."""
    X_full, y_full = _load_full_arrhythmia()
    n = min(int(max(300, max_points)), len(X_full))
    X_slice = X_full[:n].copy()
    y_slice = y_full[:n].copy()
    feature_names = [f"attr_{i + 1}" for i in range(X_slice.shape[1])]
    return StreamData(
        name=STREAM_ARRHYTHMIA,
        description=(
            f"ODDS Arrhythmia records: {n} steps, {X_slice.shape[1]} features, "
            f"{int(y_slice.sum())} labeled anomalies."
        ),
        X=X_slice,
        y=y_slice,
        feature_names=feature_names,
        timestamps=None,
        seasonal_period=24,
    )


@lru_cache(maxsize=1)
def _load_full_creditcard() -> tuple[np.ndarray, np.ndarray]:
    """Load and cache the ULB Credit Card Fraud stream."""
    X, y = Data().get_data("creditcard/creditcard.arff", download=True)
    return X.astype(np.float64), y.astype(int)


def load_creditcard_stream(max_points: int = 1500) -> StreamData:
    """Load a chronological slice of ULB Credit Card transactions containing real frauds."""
    X_full, y_full = _load_full_creditcard()
    n = min(int(max(300, max_points)), len(X_full))

    fraud_indices = np.flatnonzero(y_full == 1)
    start = 0
    if len(fraud_indices) > 0 and n < len(X_full):
        # Position near an early fraud cluster while keeping an anomaly-free warm-up prefix.
        target_fraud = int(fraud_indices[min(2, len(fraud_indices) - 1)])
        start = max(0, min(target_fraud - min(450, n // 3), len(X_full) - n))

    end = start + n
    X_slice = X_full[start:end].copy()
    y_slice = y_full[start:end].copy()
    feature_names = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]

    return StreamData(
        name=STREAM_CREDITCARD,
        description=(
            f"Chronological slice of {n} European card transactions (30 features, "
            f"{int(y_slice.sum())} fraudulent transactions)."
        ),
        X=X_slice,
        y=y_slice,
        feature_names=feature_names,
        timestamps=None,
        seasonal_period=24,
    )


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

    first_row = [cell.strip() for cell in rows[0]]
    has_header = any(cell != "" and not _is_float(cell) for cell in first_row)
    if has_header:
        headers = [cell or f"feature_{idx}" for idx, cell in enumerate(first_row)]
        data_rows = rows[1:]
    else:
        headers = [f"feature_{idx}" for idx in range(len(first_row))]
        data_rows = rows

    if len(data_rows) < 10:
        raise ValueError("Uploaded CSV must contain at least 10 data rows after the header.")
    return headers, data_rows[: int(max(10, max_points))]


def _detect_csv_columns(
    headers: list[str], data_rows: list[list[str]]
) -> tuple[list[int], int | None]:
    # Identify columns that parse cleanly as numeric across at least half the rows.
    numeric_cols: list[int] = []
    label_col: int | None = None
    for col_idx, col_name in enumerate(headers):
        values = [r[col_idx].strip() if col_idx < len(r) else "" for r in data_rows]
        numeric_count = sum(1 for v in values if v != "" and _is_float(v))
        if numeric_count < max(1, len(data_rows) // 2):
            continue
        if col_name.lower() in _LABEL_COLUMN_NAMES and label_col is None:
            parsed = [float(v) for v in values if v != "" and _is_float(v)]
            if set(parsed) <= {0.0, 1.0}:
                label_col = col_idx
                continue
        numeric_cols.append(col_idx)
    if not numeric_cols:
        raise ValueError("Uploaded CSV has no numeric feature columns.")
    return numeric_cols, label_col


def _parse_float_column(data_rows: list[list[str]], col_idx: int) -> np.ndarray:
    col = np.empty(len(data_rows), dtype=np.float64)
    last_val = 0.0
    for row_i, row in enumerate(data_rows):
        raw_cell = row[col_idx].strip() if col_idx < len(row) else ""
        val = float(raw_cell) if raw_cell != "" and _is_float(raw_cell) else np.nan
        if np.isfinite(val):
            last_val = val
        else:
            val = last_val
        col[row_i] = val
    return col


def _parse_label_column(data_rows: list[list[str]], label_col: int) -> np.ndarray:
    labels = np.zeros(len(data_rows), dtype=int)
    for row_i, row in enumerate(data_rows):
        if label_col < len(row):
            raw_cell = row[label_col].strip()
            if _is_float(raw_cell):
                labels[row_i] = int(float(raw_cell))
    return labels


def _extract_csv_arrays(
    data_rows: list[list[str]],
    numeric_cols: list[int],
    label_col: int | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    X = np.column_stack([_parse_float_column(data_rows, col_idx) for col_idx in numeric_cols])
    y = _parse_label_column(data_rows, label_col) if label_col is not None else None
    return X, y


def parse_csv_stream(csv_input: str | bytes, max_points: int = 2500) -> StreamData:
    """Parse an uploaded CSV file into a clean numeric StreamData object."""
    headers, data_rows = _parse_csv_rows(csv_input, max_points)
    numeric_cols, label_col = _detect_csv_columns(headers, data_rows)
    X, y = _extract_csv_arrays(data_rows, numeric_cols, label_col)

    feature_names = [headers[idx] for idx in numeric_cols]
    label_note = f"{int(y.sum())} labeled anomalies" if y is not None else "no label column"
    return StreamData(
        name="Uploaded CSV",
        description=f"Uploaded CSV stream: {len(X)} rows, {len(feature_names)} numeric features ({label_note}).",
        X=X,
        y=y,
        feature_names=feature_names,
        timestamps=None,
        seasonal_period=24,
    )


def load_stream(
    stream_name: str,
    max_points: int = 1200,
    csv_data: bytes | str | None = None,
) -> StreamData:
    """Load the requested stream by name, falling back cleanly if CSV is omitted."""
    if stream_name == STREAM_SYNTHETIC:
        return make_synthetic_drift_stream(num_points=max_points)
    if stream_name == STREAM_NYC_TAXI:
        return load_nyc_taxi_stream(max_points=max_points)
    if stream_name == STREAM_ARRHYTHMIA:
        return load_arrhythmia_stream(max_points=max_points)
    if stream_name == STREAM_CREDITCARD:
        return load_creditcard_stream(max_points=max_points)
    if stream_name == STREAM_CSV:
        if csv_data is None:
            raise ValueError("Upload a CSV file to run in 'Upload CSV' mode.")
        return parse_csv_stream(csv_data, max_points=max_points)
    raise ValueError(f"Unknown stream choice: {stream_name!r}")


def apply_injected_anomalies(
    stream: StreamData,
    injected: list[dict[str, Any]],
) -> tuple[StreamData, np.ndarray]:
    """Return a copy of `stream` with user-injected anomalies applied."""
    X = stream.X.copy()
    y = stream.y.copy() if stream.y is not None else np.zeros(len(X), dtype=int)
    has_any_labels = stream.y is not None
    injected_mask = np.zeros(len(X), dtype=bool)
    stds = np.std(X, axis=0)
    scales = np.where(stds > 1e-8, stds, 1.0)

    for item in injected:
        idx = int(item["index"])
        feat_idx = int(item["feature_idx"])
        sigma = float(item["magnitude_sigma"])
        if 0 <= idx < len(X) and 0 <= feat_idx < X.shape[1]:
            X[idx, feat_idx] += sigma * float(scales[feat_idx])
            y[idx] = 1
            injected_mask[idx] = True
            has_any_labels = True

    updated = StreamData(
        name=stream.name,
        description=stream.description,
        X=X,
        y=y if has_any_labels else None,
        feature_names=stream.feature_names,
        timestamps=stream.timestamps,
        seasonal_period=stream.seasonal_period,
    )
    return updated, injected_mask


def _safe_feature_bounds(X_prefix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite, strictly ordered bounds from an initial prefix."""
    mins, maxes = get_minmax_array(X_prefix)
    span = np.where(maxes > mins, maxes - mins, 1.0)
    # Give HalfSpaceTrees modest headroom around the warm-up prefix.
    return mins - 0.1 * span, maxes + 0.1 * span


def _build_lop_preset(X: np.ndarray, warmup: int) -> tuple[BaseModel, int | None]:
    init_len = min(len(X), max(15, min(60, warmup)))
    return (
        LocalOutlierProbability(
            initial_X=X[:init_len], num_neighbors=min(10, max(1, init_len - 1))
        ),
        None,
    )


def _build_rshash_preset(prefix: np.ndarray) -> tuple[BaseModel, int | None]:
    mins, maxes = _safe_feature_bounds(prefix)
    return RSHash(feature_mins=mins, feature_maxes=maxes, random_state=0), None


def _build_hst_preset(prefix: np.ndarray, warmup: int) -> tuple[BaseModel, int | None]:
    mins, maxes = _safe_feature_bounds(prefix)
    return (
        HalfSpaceTrees(
            feature_mins=mins,
            feature_maxes=maxes,
            window_size=min(200, max(50, warmup)),
            num_trees=25,
            random_state=0,
        ),
        None,
    )


def _build_seasonal_hybrid_esd_preset(
    X: np.ndarray, seasonal_period: int, uni_idx: int
) -> tuple[BaseModel, int | None]:
    period = max(4, min(seasonal_period, max(4, len(X) // 6)))
    win = min(len(X) - 1, max(2 * period + 2, 4 * period))
    return SeasonalHybridESD(period=period, window_size=win, direction="both", alpha=0.01), uni_idx


def _make_preset_detector(
    name: str,
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    primary_feature_idx: int,
) -> tuple[BaseModel, str, int | None] | None:
    is_uni = X.shape[1] == 1
    uni_idx = 0 if is_uni else primary_feature_idx
    prefix = X[: max(10, warmup)]

    presets = {
        "LocalOutlierProbability": lambda: _build_lop_preset(X, warmup),
        "RSHash": lambda: _build_rshash_preset(prefix),
        "HalfSpaceTrees": lambda: _build_hst_preset(prefix, warmup),
        "SeasonalHybridESD": lambda: _build_seasonal_hybrid_esd_preset(X, seasonal_period, uni_idx),
        "SmartSifter": lambda: (SmartSifter(random_state=0), None),
        "KNNCAD": lambda: (KNNCAD(probationary_period=max(20, min(warmup, len(X) // 3))), uni_idx),
        "LODA": lambda: (LODA(random_state=0), None),
        "RobustRandomCutForest": lambda: (
            RobustRandomCutForest(
                num_trees=20,
                tree_size=128,
                shingle_size=4 if is_uni else 1,
                time_decay=0.01,
                random_state=0,
            ),
            None,
        ),
        "xStream": lambda: (
            xStream(
                num_components=min(60, max(16, X.shape[1] * 4)),
                n_chains=40,
                depth=12,
                window_size=50,
                random_state=0,
            ),
            None,
        ),
        "MedianAbsoluteDeviation": lambda: (
            MedianAbsoluteDeviation(window_size=min(300, max(50, warmup))),
            uni_idx,
        ),
    }
    builder = presets.get(name)
    if builder is None:
        return None
    model, feat_idx = builder()
    return model, name, feat_idx


def _apply_generic_detector_overrides(
    name: str,
    sig: inspect.Signature,
    req: set[str],
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    kwargs: dict[str, Any],
) -> None:
    if "period" in req or "period" in sig.parameters:
        kwargs["period"] = max(4, min(seasonal_period, max(4, len(X) // 6)))
    if "window_size" in sig.parameters and name in ("SeasonalESD", "SeasonalHybridESD"):
        period_val = kwargs["period"]
        kwargs["window_size"] = min(len(X) - 1, max(2 * period_val + 2, 4 * period_val))
    elif "window_size" in req:
        kwargs["window_size"] = min(200, max(50, warmup))
    if name == "SAND" and "batch_size" in sig.parameters:
        kwargs["batch_size"] = min(256, max(32, warmup))
    if name == "MStream" and "log_transform" in sig.parameters and float(X.min()) <= -1.0:
        kwargs["log_transform"] = False
    if "random_state" in sig.parameters:
        kwargs["random_state"] = 0


def _build_generic_detector_kwargs(
    name: str,
    cls: Any,
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    feat_idx: int | None,
) -> dict[str, Any]:
    req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
    sig = inspect.signature(cls.__init__)
    prefix = X[: max(10, warmup)]
    prefix_1d = prefix[:, feat_idx : feat_idx + 1] if feat_idx is not None else prefix
    mins, maxes = _safe_feature_bounds(prefix_1d)
    defaults: dict[str, Any] = {
        "feature_mins": mins,
        "feature_maxes": maxes,
        "min_val": float(mins.min()),
        "max_val": float(maxes.max()),
        "initial_X": X[: min(len(X), max(15, min(60, warmup)))],
        "input_shape": int(X.shape[1]) if feat_idx is None else 1,
        "probationary_period": max(50, min(warmup, len(X) // 3)),
        "window_length": min(24, max(8, len(X) // 12)),
        "subsequence_length": 10,
    }
    kwargs: dict[str, Any] = {k: v for k, v in defaults.items() if k in req}
    _apply_generic_detector_overrides(name, sig, req, X, warmup, seasonal_period, kwargs)
    return kwargs


def _make_generic_detector(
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
    feat_idx: int | None = None
    if kind in ("univariate", "timestamped"):
        feat_idx = 0 if X.shape[1] == 1 else primary_feature_idx
    kwargs = _build_generic_detector_kwargs(name, cls, X, warmup, seasonal_period, feat_idx)
    return cls(**kwargs), name, feat_idx


def _make_detector(
    name: str,
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    primary_feature_idx: int,
) -> tuple[BaseModel, str, int | None]:
    """Instantiate a detector and return `(model, display_name, univariate_feature_idx)`."""
    preset = _make_preset_detector(name, X, warmup, seasonal_period, primary_feature_idx)
    if preset is not None:
        return preset
    return _make_generic_detector(name, X, warmup, seasonal_period, primary_feature_idx)


def _make_calibrator(
    calibrator_name: str,
    calibrator_window: int,
    threshold: float,
    warmup: int,
    num_points: int,
) -> BasePostprocessor:
    """Instantiate the selected probability calibrator with valid parameters."""
    if calibrator_name == CALIBRATOR_CONFORMAL:
        return ConformalProbabilityCalibrator(window_size=int(max(20, calibrator_window)))
    if calibrator_name == CALIBRATOR_SPOT:
        # Enforce SPOT constraints: 0 < q < 1 - level and num_init < stream length.
        level = min(0.95, max(0.80, threshold - 0.02))
        q = max(1e-4, min(1.0 - level - 1e-4, 1.0 - threshold))
        num_init = min(max(60, warmup), max(60, num_points // 3))
        return SPOTProbabilityCalibrator(
            q=float(q),
            num_init=int(num_init),
            level=float(level),
            depth=0,
            max_peaks=500,
        )
    cal_cls = getattr(prob_cal, calibrator_name, None)
    if cal_cls is not None and issubclass(cal_cls, BasePostprocessor):
        if calibrator_name == "SPOTProbabilityCalibrator":
            return _make_calibrator(
                CALIBRATOR_SPOT, calibrator_window, threshold, warmup, num_points
            )
        sig = inspect.signature(cal_cls.__init__)
        kw: dict[str, Any] = {}
        if "window_size" in sig.parameters:
            kw["window_size"] = int(max(20, calibrator_window))
        return cal_cls(**kw)
    raise ValueError(f"Unsupported calibrator: {calibrator_name!r}")


def _compute_metrics(
    y: np.ndarray | None,
    raw_scores: np.ndarray,
    alerts: np.ndarray,
    warmup: int,
    injected_mask: np.ndarray,
) -> tuple[float | None, float | None, float | None, float | None, int, int]:
    """Compute post-warmup AUROC, AUPR, precision, recall, and injected catch count."""
    injected_indices = np.flatnonzero(injected_mask)
    injected_total = int(len(injected_indices))
    injected_caught = int(alerts[injected_indices].sum()) if injected_total > 0 else 0

    if y is None or warmup >= len(y):
        return None, None, None, None, injected_caught, injected_total

    y_eval = y[warmup:]
    scores_eval = raw_scores[warmup:]
    alerts_eval = alerts[warmup:]
    if len(np.unique(y_eval)) < 2:
        return None, None, None, None, injected_caught, injected_total

    auroc_m = AUROCMetric()
    aupr_m = AUPRMetric()
    prec_m = PrecisionMetric()
    rec_m = RecallMetric()
    auroc_m.update_batch(y_eval, scores_eval)
    aupr_m.update_batch(y_eval, scores_eval)
    prec_m.update_batch(y_eval, alerts_eval)
    rec_m.update_batch(y_eval, alerts_eval)
    return (
        auroc_m.get(),
        aupr_m.get(),
        prec_m.get(),
        rec_m.get(),
        injected_caught,
        injected_total,
    )


def _explain_step(
    stream: StreamData,
    inspect_step: int,
    loda_pre_fit: tuple[np.ndarray, float] | None,
) -> ExplanationResult:
    """Compute LODA.explain_partial() attribution at `inspect_step`."""
    x_point = stream.X[inspect_step]
    if loda_pre_fit is None:
        loda = LODA(random_state=0)
        for idx in range(inspect_step):
            loda.fit_partial(stream.X[idx])
        raw_score = float(loda.score_partial(x_point))
        raw_contrib = loda.explain_partial(x_point)
    else:
        raw_contrib, raw_score = loda_pre_fit

    if stream.is_univariate:
        hist = stream.X[: max(1, inspect_step), 0]
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med))) * 1.4826
        scale = mad if mad > 1e-8 else (float(np.std(hist)) or 1.0)
        z = abs(float(x_point[0]) - med) / scale
        return ExplanationResult(
            step=inspect_step,
            feature_names=stream.feature_names,
            contributions=np.array([z], dtype=np.float64),
            loda_raw_score=float(raw_score),
            note=(
                "Univariate stream (1 feature): showing robust |x - median| / MAD deviation, "
                "since LODA.explain_partial() requires at least 2 features."
            ),
        )

    contributions = np.nan_to_num(raw_contrib, nan=0.0)
    top_idx = int(np.argmax(contributions))
    return ExplanationResult(
        step=inspect_step,
        feature_names=stream.feature_names,
        contributions=contributions,
        loda_raw_score=float(raw_score),
        note=(
            f"LODA.explain_partial() one-tailed t-statistics at step {inspect_step}: "
            f"top feature is '{stream.feature_names[top_idx]}' ({contributions[top_idx]:.2f})."
        ),
    )


def _calibrator_code_snippet(
    calibrator_name: str,
    calibrator_window: int,
    threshold: float,
    warmup: int,
) -> tuple[str, str]:
    if calibrator_name == CALIBRATOR_CONFORMAL:
        return (
            "ConformalProbabilityCalibrator",
            f"ConformalProbabilityCalibrator(window_size={int(calibrator_window)})",
        )
    if calibrator_name in (CALIBRATOR_SPOT, "SPOTProbabilityCalibrator"):
        level = min(0.95, max(0.80, threshold - 0.02))
        q = max(1e-4, min(1.0 - level - 1e-4, 1.0 - threshold))
        return (
            "SPOTProbabilityCalibrator",
            f"SPOTProbabilityCalibrator(q={q:.4g}, num_init={int(warmup)}, level={level:.2f})",
        )
    cal_type = getattr(prob_cal, calibrator_name, None)
    if cal_type is not None and "window_size" in inspect.signature(cal_type.__init__).parameters:
        return calibrator_name, f"{calibrator_name}(window_size={int(calibrator_window)})"
    return calibrator_name, f"{calibrator_name}()"


def _dataset_code_snippet(stream_name: str) -> tuple[str, bool]:
    presets = {
        STREAM_NYC_TAXI: 'X, y = Data().get_data("nab/realKnownCause/nyc_taxi.csv")',
        STREAM_ARRHYTHMIA: 'X, y = Data().get_data("arrhythmia.mat")',
        STREAM_CREDITCARD: 'X, y = Data().get_data("creditcard/creditcard.arff")',
    }
    if stream_name in presets:
        return presets[stream_name], True
    data_line = "# Stream rows of shape (num_features,) in arrival order"
    if stream_name == STREAM_SYNTHETIC:
        return data_line + "\nX = np.random.default_rng(42).normal(size=(1200, 4))\ny = None", False
    return data_line + "\nX = np.loadtxt('stream.csv', delimiter=',', skiprows=1)\ny = None", False


def _detector_code_snippet(primary: str, warmup: int) -> tuple[str, Any]:
    presets = {
        "LocalOutlierProbability": f"LocalOutlierProbability(initial_X=X[:{min(60, warmup)}])",
        "RSHash": (
            f"RSHash(feature_mins=X[:{warmup}].min(axis=0), "
            f"feature_maxes=X[:{warmup}].max(axis=0), random_state=0)"
        ),
        "HalfSpaceTrees": (
            f"HalfSpaceTrees(feature_mins=X[:{warmup}].min(axis=0), "
            f"feature_maxes=X[:{warmup}].max(axis=0), random_state=0)"
        ),
        "SeasonalHybridESD": "SeasonalHybridESD(period=48, window_size=192, direction='both')",
        "MedianAbsoluteDeviation": (
            f"MedianAbsoluteDeviation(window_size={min(300, max(50, warmup))})"
        ),
        "KNNCAD": f"KNNCAD(probationary_period={warmup})",
    }
    cls = getattr(pysad.models, primary, None)
    if primary in presets:
        return presets[primary], cls

    req = (
        set(cls._required_init_params()) if cls and hasattr(cls, "_required_init_params") else set()
    )
    sig = inspect.signature(cls.__init__) if cls else None
    param_exprs = [
        ("feature_mins", f"feature_mins=X[:{warmup}].min(axis=0)"),
        ("feature_maxes", f"feature_maxes=X[:{warmup}].max(axis=0)"),
        ("min_val", f"min_val=float(X[:{warmup}].min())"),
        ("max_val", f"max_val=float(X[:{warmup}].max())"),
        ("initial_X", f"initial_X=X[:{min(60, warmup)}]"),
        ("input_shape", "input_shape=X.shape[1]"),
    ]
    args = [expr for param, expr in param_exprs if param in req]
    if "period" in req or (sig is not None and "period" in sig.parameters):
        args.append("period=24")
    if "probationary_period" in req:
        args.append(f"probationary_period={max(50, warmup)}")
    if "window_length" in req:
        args.append("window_length=24")
    if "subsequence_length" in req:
        args.append("subsequence_length=10")
    if sig is not None and "random_state" in sig.parameters:
        args.append("random_state=0")
    return f"{primary}({', '.join(args)})", cls


def generate_pipeline_code(
    stream_name: str,
    detectors: list[str],
    calibrator_name: str,
    threshold: float,
    calibrator_window: int,
    warmup: int,
) -> str:
    """Build a reproducible PySAD pipeline snippet matching the active configuration."""
    primary = detectors[0]
    cal_cls, cal_init = _calibrator_code_snippet(
        calibrator_name, calibrator_window, threshold, warmup
    )
    data_line, needs_data = _dataset_code_snippet(stream_name)
    model_expr, primary_cls = _detector_code_snippet(primary, warmup)

    imports: list[str] = []
    if not needs_data:
        imports.append("import numpy as np")
    imports.extend(
        [
            f"from pysad.models import {primary}",
            f"from pysad.transform.probability_calibration import {cal_cls}",
            "from pysad.utils import ArrayStreamer, Data"
            if needs_data
            else "from pysad.utils import ArrayStreamer",
        ]
    )

    explain_block = ""
    if primary == "LODA" or (primary_cls is not None and hasattr(primary_cls, "explain_partial")):
        explain_block = (
            "\n        # Rank features contributing to this alert\n"
            "        top = pipeline.model.explain_partial(x).argsort()[::-1][:3]"
        )

    kind = primary_cls._effective_input_kind() if primary_cls is not None else "multivariate"
    if kind == "timestamped":
        loop_input = "np.array([float(t * 1800), float(x[0])])"
    elif kind == "univariate":
        loop_input = "x[:1]"
    else:
        loop_input = "x"

    comparison_note = (
        [f"# Also compared in playground: {', '.join(detectors[1:])}"] if len(detectors) > 1 else []
    )
    lines = [
        *imports,
        "",
        data_line,
        *comparison_note,
        f"pipeline = {model_expr} | {cal_init}",
        "alerts = []",
        "",
        "for t, x in enumerate(ArrayStreamer().iter(X)):",
        f"    score = pipeline.fit_score_partial({loop_input})",
        f"    if t >= {warmup} and score >= {threshold:.3f}:",
        f"        alerts.append(t){explain_block}",
    ]
    return "\n".join(lines)


class LiveSession:
    """Score a finite stream in batches without restarting the models.

    Args:
        stream_name (str): Stream preset or CSV input.
        detectors (list[str]): Names of up to three detectors.
        calibrator_name (str): Probability calibrator name.
        threshold (float): Alert threshold (Default=0.985).
        calibrator_window (int): Calibration window size (Default=350).
        max_points (int): Stream length limit (Default=1200).
        csv_data (bytes | str | None): CSV content (Default=None).
        injected (list[dict[str, Any]] | None): Spike settings (Default=None).
        primary_feature_name (str | None): Feature to plot (Default=None).
    """

    def __init__(
        self,
        stream_name: str,
        detectors: list[str],
        calibrator_name: str,
        threshold: float = 0.985,
        calibrator_window: int = 350,
        max_points: int = 1200,
        csv_data: bytes | str | None = None,
        injected: list[dict[str, Any]] | None = None,
        primary_feature_name: str | None = None,
    ) -> None:
        base = load_stream(stream_name, max_points=max_points, csv_data=csv_data)
        self.stream, _ = apply_injected_anomalies(base, injected or [])
        n = self.stream.num_points
        self.warmup = min(max(60, n // 6), max(60, n - 40))
        self.feature_idx = (
            self.stream.feature_names.index(primary_feature_name)
            if primary_feature_name in self.stream.feature_names
            else 0
        )
        self.threshold = threshold
        self.step = 0
        selected = [d for d in detectors if d in _SUPPORTED_DETECTORS][:3]
        self.models = []
        for name in selected or ["LocalOutlierProbability"]:
            model, _, feature_idx = _make_detector(
                name,
                self.stream.X,
                warmup=self.warmup,
                seasonal_period=self.stream.seasonal_period,
                primary_feature_idx=self.feature_idx,
            )
            calibrator = _make_calibrator(
                calibrator_name,
                calibrator_window=calibrator_window,
                threshold=threshold,
                warmup=self.warmup,
                num_points=n,
            )
            self.models.append((model, calibrator, feature_idx))

    def next_batch(self, size: int = 8) -> dict[str, Any]:
        """Return new values, calibrated scores, and alerts in stream order.

        Args:
            size (int): Maximum points to score (Default=8).

        Returns:
            dict[str, Any]: Points and a flag for the end of the stream.
        """
        points = []
        end = min(self.step + size, self.stream.num_points)
        while self.step < end:
            x = self.stream.X[self.step]
            scores = []
            for model, calibrator, feature_idx in self.models:
                sample = _format_detector_input(model, x, step=self.step, feature_idx=feature_idx)
                raw = float(model.fit_score_partial(sample))
                scores.append(float(calibrator.fit_transform_partial(raw)))
            points.append(
                {
                    "step": self.step,
                    "value": float(x[self.feature_idx]),
                    "scores": scores,
                    "alerts": [
                        self.step >= self.warmup and score >= self.threshold for score in scores
                    ],
                }
            )
            self.step += 1
        return {"points": points, "done": self.step == self.stream.num_points}


def _resolve_inspect_step(
    inspect_step: int | None, warmup: int, num_points: int, injected_mask: np.ndarray
) -> int | None:
    if inspect_step is not None:
        return int(np.clip(inspect_step, min(warmup, num_points - 1), num_points - 1))
    if injected_mask.any():
        return int(np.flatnonzero(injected_mask)[-1])
    return None


def _run_single_detector(
    det_name: str,
    stream: StreamData,
    injected_mask: np.ndarray,
    calibrator_name: str,
    threshold: float,
    calibrator_window: int,
    warmup: int,
    primary_feat_idx: int,
    target_inspect_step: int | None,
    loda_snapshots: dict[int, tuple[np.ndarray, float]],
) -> DetectorTrace:
    n = stream.num_points
    model, display_name, uni_feat_idx = _make_detector(
        det_name,
        stream.X,
        warmup=warmup,
        seasonal_period=stream.seasonal_period,
        primary_feature_idx=primary_feat_idx,
    )
    calibrator = _make_calibrator(
        calibrator_name,
        calibrator_window=calibrator_window,
        threshold=threshold,
        warmup=warmup,
        num_points=n,
    )
    if uni_feat_idx is not None and not stream.is_univariate:
        display_name = f"{display_name} ({stream.feature_names[uni_feat_idx]})"

    raw_scores = np.empty(n, dtype=np.float64)
    cal_scores = np.empty(n, dtype=np.float64)
    capture_loda = isinstance(model, LODA) and target_inspect_step is not None

    total_model_sec = 0.0
    for t in range(n):
        x_in = _format_detector_input(model, stream.X[t], step=t, feature_idx=uni_feat_idx)
        if capture_loda and t == target_inspect_step:
            # Capture the exact pre-fit explanation and score at step t.
            loda_snapshots[t] = (model.explain_partial(x_in), float(model.score_partial(x_in)))

        t0 = time.perf_counter()
        raw = float(model.fit_score_partial(x_in))
        total_model_sec += time.perf_counter() - t0

        raw_scores[t] = raw
        cal_scores[t] = float(calibrator.fit_transform_partial(raw))

    alerts = (np.arange(n) >= warmup) & (cal_scores >= threshold)
    us_per_point = (total_model_sec / max(1, n)) * 1e6
    pps = n / max(total_model_sec, 1e-9)
    auroc, aupr, precision, recall, inj_caught, inj_total = _compute_metrics(
        stream.y,
        raw_scores,
        alerts,
        warmup=warmup,
        injected_mask=injected_mask,
    )
    return DetectorTrace(
        name=det_name,
        display_name=display_name,
        raw_scores=raw_scores,
        calibrated_scores=cal_scores,
        alerts=alerts,
        us_per_point=us_per_point,
        points_per_second=pps,
        auroc=auroc,
        aupr=aupr,
        precision=precision,
        recall=recall,
        injected_caught=inj_caught,
        injected_total=inj_total,
    )


def run_playground(
    stream_name: str,
    detectors: list[str],
    calibrator_name: str,
    threshold: float = 0.985,
    calibrator_window: int = 350,
    max_points: int = 1200,
    csv_data: bytes | str | None = None,
    injected: list[dict[str, Any]] | None = None,
    inspect_step: int | None = None,
    primary_feature_name: str | None = None,
) -> PlaygroundResult:
    """Execute selected streaming detectors side by side on the chosen stream."""
    selected = [d for d in detectors if d in _SUPPORTED_DETECTORS][:3] or [
        "LocalOutlierProbability"
    ]
    base_stream = load_stream(stream_name, max_points=max_points, csv_data=csv_data)
    stream, injected_mask = apply_injected_anomalies(base_stream, injected or [])
    n = stream.num_points
    warmup = min(max(60, n // 6), max(60, n - 40))

    primary_feat_idx = (
        stream.feature_names.index(primary_feature_name)
        if primary_feature_name and primary_feature_name in stream.feature_names
        else 0
    )
    target_inspect_step = _resolve_inspect_step(inspect_step, warmup, n, injected_mask)
    loda_snapshots: dict[int, tuple[np.ndarray, float]] = {}
    traces = [
        _run_single_detector(
            det_name,
            stream,
            injected_mask,
            calibrator_name,
            threshold,
            calibrator_window,
            warmup,
            primary_feat_idx,
            target_inspect_step,
            loda_snapshots,
        )
        for det_name in selected
    ]

    if target_inspect_step is None:
        # Pick the highest-scoring post-warmup point from the primary trace.
        post_scores = traces[0].calibrated_scores[warmup:]
        target_inspect_step = warmup + int(np.argmax(post_scores)) if len(post_scores) else n - 1

    explanation = _explain_step(
        stream,
        inspect_step=target_inspect_step,
        loda_pre_fit=loda_snapshots.get(target_inspect_step),
    )
    code = generate_pipeline_code(
        stream_name=stream_name,
        detectors=selected,
        calibrator_name=calibrator_name,
        threshold=threshold,
        calibrator_window=calibrator_window,
        warmup=warmup,
    )
    status_note = f"{stream.description} Warm-up: first {warmup} steps."
    if injected_mask.any():
        status_note += f" Injected anomalies: {int(injected_mask.sum())}."

    return PlaygroundResult(
        stream=stream,
        injected_mask=injected_mask,
        warmup=warmup,
        threshold=threshold,
        calibrator_name=calibrator_name,
        traces=traces,
        explanation=explanation,
        pipeline_code=code,
        status_note=status_note,
    )


def run_playground_json(
    stream_name: str,
    detectors: list[str],
    calibrator_name: str,
    threshold: float = 0.985,
    calibrator_window: int = 350,
    max_points: int = 1200,
    csv_data: bytes | str | None = None,
    injected: list[dict[str, Any]] | None = None,
    inspect_step: int | None = None,
    primary_feature_name: str | None = None,
) -> str:
    """Serialize `run_playground(...)` output cleanly as JSON for Pyodide / JS UI callers."""
    result = run_playground(
        stream_name=stream_name,
        detectors=detectors,
        calibrator_name=calibrator_name,
        threshold=threshold,
        calibrator_window=calibrator_window,
        max_points=max_points,
        csv_data=csv_data,
        injected=injected,
        inspect_step=inspect_step,
        primary_feature_name=primary_feature_name,
    )
    stream = result.stream
    exp = result.explanation

    if stream.num_features > 4:
        ranked = np.argsort(exp.contributions)[::-1][:4].tolist()
        feature_indices = sorted(set(ranked))
    else:
        feature_indices = list(range(stream.num_features))

    plotted_features = [
        {
            "name": stream.feature_names[idx],
            "values": [round(float(v), 5) for v in stream.X[:, idx]],
        }
        for idx in feature_indices
    ]
    labeled_indices = (
        np.flatnonzero(stream.y == 1).astype(int).tolist()
        if stream.y is not None and stream.y.any()
        else []
    )
    primary_plot_idx = feature_indices[0]
    labeled_primary_values = [
        round(float(stream.X[i, primary_plot_idx]), 5) for i in labeled_indices
    ]

    order = np.argsort(exp.contributions)
    if len(order) > 12:
        order = order[-12:]

    payload = {
        "stream": {
            "name": stream.name,
            "description": stream.description,
            "num_points": stream.num_points,
            "num_features": stream.num_features,
            "is_univariate": stream.is_univariate,
            "feature_names": stream.feature_names,
            "timestamps": stream.timestamps is not None,
            "x_axis": stream.timestamps
            if stream.timestamps is not None
            else list(range(stream.num_points)),
            "plotted_features": plotted_features,
            "labeled_indices": labeled_indices,
            "labeled_primary_values": labeled_primary_values,
        },
        "warmup": result.warmup,
        "threshold": result.threshold,
        "calibrator_name": result.calibrator_name,
        "status_note": result.status_note,
        "pipeline_code": result.pipeline_code,
        "injected_indices": np.flatnonzero(result.injected_mask).astype(int).tolist(),
        "traces": [
            {
                "name": tr.name,
                "display_name": tr.display_name,
                "calibrated_scores": [round(float(v), 5) for v in tr.calibrated_scores],
                "alert_indices": np.flatnonzero(tr.alerts).astype(int).tolist(),
                "alert_scores": [
                    round(float(tr.calibrated_scores[i]), 5) for i in np.flatnonzero(tr.alerts)
                ],
                "alerts_count": int(tr.alerts.sum()),
                "auroc": None if tr.auroc is None else round(float(tr.auroc), 4),
                "aupr": None if tr.aupr is None else round(float(tr.aupr), 4),
                "precision": None if tr.precision is None else round(float(tr.precision), 4),
                "recall": None if tr.recall is None else round(float(tr.recall), 4),
                "injected_caught": tr.injected_caught,
                "injected_total": tr.injected_total,
                "us_per_point": round(float(tr.us_per_point), 2),
                "points_per_second": round(float(tr.points_per_second), 1),
            }
            for tr in result.traces
        ],
        "explanation": {
            "step": exp.step,
            "loda_raw_score": round(float(exp.loda_raw_score), 4),
            "note": exp.note,
            "feature_names": [exp.feature_names[int(i)] for i in order],
            "contributions": [round(float(exp.contributions[int(i)]), 4) for i in order],
        },
    }
    return json.dumps(payload)


def _format_detector_input(
    model: BaseModel, x: np.ndarray, *, step: int, feature_idx: int | None
) -> np.ndarray:
    """Adapt feature vector `x` for univariate or timestamped detectors when needed."""
    if feature_idx is None:
        return x
    if model._effective_input_kind() == "timestamped":
        return np.array([float(step * 1800), float(x[feature_idx])], dtype=np.float64)
    return x[feature_idx : feature_idx + 1]


def build_manifest_json(wheel_name: str, benchmark_dir: Path | None = None) -> str:
    """Build manifest.json with wheel path and auto-discovered detectors/calibrators."""
    summary_ranks: dict[str, int] = {}
    if benchmark_dir is not None and (benchmark_dir / "summary.csv").is_file():
        with (benchmark_dir / "summary.csv").open(encoding="utf-8", newline="") as f:
            for rank_idx, row in enumerate(csv.DictReader(f), start=1):
                raw_det = row.get("Detector", "")
                if "~pysad.models." in raw_det:
                    det_name = raw_det.split("~pysad.models.")[-1].rstrip("`").strip()
                    summary_ranks[det_name] = rank_idx

    detectors = sorted(
        _DISCOVERED_DETECTORS,
        key=lambda d: (summary_ranks.get(d["name"], 999), d["name"]),
    )
    payload = {
        "wheel": wheel_name,
        "detectors": detectors,
        "calibrators": discover_calibrators(),
    }
    return json.dumps(payload, separators=(",", ":"))


def build_initial_snapshot_json() -> str:
    """Build compact precomputed default JSON for instant browser first paint."""
    raw = run_playground_json(
        stream_name=STREAM_SYNTHETIC,
        detectors=DEFAULT_DETECTORS,
        calibrator_name=CALIBRATOR_CONFORMAL,
        threshold=0.985,
        calibrator_window=350,
        max_points=1200,
    )
    payload = json.loads(raw)
    payload["precomputed"] = True
    for tr in payload["traces"]:
        # Omit build-host timing until the visitor's WebAssembly runtime runs live.
        tr["us_per_point"] = None
        tr["points_per_second"] = None
    return json.dumps(payload, separators=(",", ":"))
