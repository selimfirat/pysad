"""Shared core utilities for PySAD evaluation engines.

This module provides common functionality used by both pysad_space and studio engines,
including stream data structures, dataset loaders, CSV parsing, metric computation,
detector input formatting, anomaly injection, and generic detector construction.
"""

from __future__ import annotations

import csv
import inspect
import io
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric
from pysad.utils import Data, get_minmax_array

# Stream name constants shared between spaces
STREAM_SYNTHETIC = "Synthetic Drift + Spikes (4 sensors)"
STREAM_NYC_TAXI = "NYC Taxi Demand (NAB, univariate)"
STREAM_ARRHYTHMIA = "Arrhythmia (ODDS, 274 features)"
STREAM_CREDITCARD = "ULB Credit Card Fraud (30 features)"
STREAM_CSV = "Upload CSV"

# Label column name variants
_LABEL_COLUMN_NAMES = {"label", "labels", "anomaly", "is_anomaly", "class", "target", "y"}

# Default detectors
DEFAULT_DETECTORS = ["LocalOutlierProbability", "RSHash", "LODA"]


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

    @property
    def is_univariate(self) -> bool:
        return self.num_features == 1


@dataclass(frozen=True)
class DetectorTrace:
    """Prequential evaluation metrics and score trace for one detector run."""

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


@lru_cache(maxsize=1)
def _load_full_nyc_taxi() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and cache the full NYC Taxi series with ISO timestamps."""
    local_dir = _find_local_data_dir("nab/realKnownCause/nyc_taxi.csv")
    loader = Data(local_dir) if local_dir is not None else Data()
    raw, y = loader.get_data(
        "nab/realKnownCause/nyc_taxi.csv", download=(local_dir is None), timestamps=True
    )
    ts = [datetime.fromtimestamp(float(v), tz=UTC).strftime("%Y-%m-%d %H:%M") for v in raw[:, 0]]
    return raw[:, 1:2].astype(np.float64), y.astype(int), ts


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


@lru_cache(maxsize=1)
def _load_full_arrhythmia() -> tuple[np.ndarray, np.ndarray]:
    """Load and cache the ODDS Arrhythmia benchmark dataset."""
    local_dir = _find_local_data_dir("arrhythmia.mat")
    loader = Data(local_dir) if local_dir is not None else Data()
    X, y = loader.get_data("arrhythmia.mat", download=(local_dir is None))
    return X.astype(np.float64), y.astype(int)


@lru_cache(maxsize=1)
def _load_full_creditcard() -> tuple[np.ndarray, np.ndarray]:
    """Load and cache the ULB Credit Card Fraud stream."""
    X, y = Data().get_data("creditcard/creditcard.arff", download=True)
    return X.astype(np.float64), y.astype(int)


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _parse_csv_rows(csv_input: str | bytes, max_points: int) -> tuple[list[str], list[list[str]]]:
    """Parse CSV input into headers and data rows."""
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
    """Identify numeric feature columns and optional label column from parsed CSV."""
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
    """Convert parsed CSV rows to NumPy arrays."""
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


def _find_local_data_dir(rel_path: str) -> str | None:
    """Return a local directory containing bundled dataset `rel_path` if available."""
    space_dir = Path(__file__).resolve().parent
    repo_root = space_dir.parents[1] if len(space_dir.parents) > 1 else space_dir
    for candidate in (space_dir / "data", repo_root / "examples" / "data"):
        if (candidate / rel_path).is_file():
            return str(candidate)
    return None


def _safe_feature_bounds(X_prefix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite, strictly ordered feature bounds with modest headroom around a prefix."""
    mins, maxes = get_minmax_array(X_prefix)
    span = np.where(maxes > mins, maxes - mins, 1.0)
    return mins - 0.1 * span, maxes + 0.1 * span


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


def _build_detector_defaults(
    cls: Any,
    req: set[str],
    X: np.ndarray,
    warmup: int,
    feat_idx: int | None,
    mins_pad: np.ndarray,
    maxes_pad: np.ndarray,
) -> dict[str, Any]:
    """Build constructor keyword arguments shared by every generic detector builder."""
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
    return {k: v for k, v in defaults.items() if k in req}


def _apply_generic_detector_overrides(
    name: str,
    sig: inspect.Signature,
    req: set[str],
    X: np.ndarray,
    warmup: int,
    seasonal_period: int,
    kwargs: dict[str, Any],
) -> None:
    """Fill detector-specific constructor overrides from stream shape and warm-up size."""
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


def _format_input(cls_kind: str, x: np.ndarray, step: int, feat_idx: int | None) -> np.ndarray:
    """Adapt feature vector `x` for univariate, timestamped, or edge detectors when needed."""
    if cls_kind == "edge":
        return x[:2]
    if feat_idx is None:
        return x
    if cls_kind == "timestamped":
        return np.array([float(step * 1800), float(x[feat_idx])], dtype=np.float64)
    return x[feat_idx : feat_idx + 1]


__all__ = [
    "DEFAULT_DETECTORS",
    "STREAM_CREDITCARD",
    "STREAM_CSV",
    "STREAM_NYC_TAXI",
    "STREAM_SYNTHETIC",
    "StreamData",
    "DetectorTrace",
    "_LABEL_COLUMN_NAMES",
    "_apply_generic_detector_overrides",
    "_build_detector_defaults",
    "_compute_metrics",
    "_detect_csv_columns",
    "_extract_csv_arrays",
    "_find_local_data_dir",
    "_format_input",
    "_is_float",
    "_load_full_arrhythmia",
    "_load_full_creditcard",
    "_load_full_nyc_taxi",
    "_parse_csv_rows",
    "_safe_feature_bounds",
    "apply_injected_anomalies",
    "make_synthetic_drift_stream",
    "parse_csv_stream",
]
