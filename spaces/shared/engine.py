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
STREAM_SPACECRAFT = "Spacecraft Telemetry (4 channels)"
STREAM_FRAUD = "Financial Fraud (card stream, 4 features)"
STREAM_AIOPS = "AIOps & Server Logs (4 metrics)"
STREAM_IOT = "Industrial IoT (turbine sensors, 4 channels)"
STREAM_NYC_TAXI = "NYC Taxi Demand (NAB, univariate)"
STREAM_ARRHYTHMIA = "Arrhythmia (ODDS, 274 features)"
STREAM_CREDITCARD = "ULB Credit Card Fraud (30 features)"
STREAM_CSV = "Upload CSV"

# Label column name variants
_LABEL_COLUMN_NAMES = {"label", "labels", "anomaly", "is_anomaly", "class", "target", "y"}

# Default detectors
DEFAULT_DETECTORS = ["LocalOutlierProbability", "RSHash", "LODA"]

# 1-click real-world domain presets shared by PySAD Space and Studio
DOMAIN_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "spacecraft",
        "title": "Spacecraft Telemetry",
        "stream_name": STREAM_SPACECRAFT,
        "summary": "Orbital power, gyro, and reaction wheel channels with brownout and torque faults.",
        "detectors": ["HalfSpaceTrees", "RSHash", "LODA"],
        "calibrator": "SPOTProbabilityCalibrator",
        "threshold": 0.985,
        "calibrator_window": 350,
        "max_points": 900,
        "primary_feature": "bus_voltage",
    },
    {
        "id": "fraud",
        "title": "Financial Fraud",
        "stream_name": STREAM_FRAUD,
        "summary": "Card transaction amount, velocity, distance, and merchant risk with fraud bursts.",
        "detectors": ["LocalOutlierProbability", "RSHash", "LODA"],
        "calibrator": "ConformalProbabilityCalibrator",
        "threshold": 0.985,
        "calibrator_window": 350,
        "max_points": 900,
        "primary_feature": "amount_usd",
    },
    {
        "id": "aiops",
        "title": "AIOps & Server Logs",
        "stream_name": STREAM_AIOPS,
        "summary": "Latency, error rate, CPU, and Drain log entropy with post-deploy drift and incidents.",
        "detectors": ["LODA", "HalfSpaceTrees", "RSHash"],
        "calibrator": "ConformalProbabilityCalibrator",
        "threshold": 0.985,
        "calibrator_window": 300,
        "max_points": 900,
        "primary_feature": "req_latency_ms",
    },
    {
        "id": "iot",
        "title": "Industrial IoT",
        "stream_name": STREAM_IOT,
        "summary": "Turbine vibration, bearing temperature, current, and acoustics with wear drift and faults.",
        "detectors": ["RSHash", "SmartSifter", "LODA"],
        "calibrator": "SPOTProbabilityCalibrator",
        "threshold": 0.985,
        "calibrator_window": 350,
        "max_points": 900,
        "primary_feature": "vibration_rms",
    },
)
DOMAIN_PRESETS_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in DOMAIN_PRESETS}
DOMAIN_PRESETS_BY_STREAM: dict[str, dict[str, Any]] = {p["stream_name"]: p for p in DOMAIN_PRESETS}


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


def make_spacecraft_telemetry_stream(num_points: int = 900, seed: int = 101) -> StreamData:
    """Generate a deterministic 4-channel spacecraft telemetry stream with orbital cycles and faults."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    orbit = 2.0 * np.pi * t / 90.0
    aging_start = int(0.55 * n)
    aging = np.clip((t - aging_start) / max(40.0, 0.15 * n), 0.0, 1.0)

    bus_voltage = 28.0 + 0.45 * np.sin(orbit) - 0.35 * aging + rng.normal(0.0, 0.08, n)
    solar_current = 12.0 + 3.2 * np.clip(np.sin(orbit), -0.3, 1.0) + rng.normal(0.0, 0.18, n)
    gyro_rate = 0.08 * np.cos(orbit) + rng.normal(0.0, 0.03, n)
    wheel_rpm = 1800.0 + 85.0 * np.sin(2.0 * orbit) + 60.0 * aging + rng.normal(0.0, 14.0, n)

    X = np.column_stack([bus_voltage, solar_current, gyro_rate, wheel_rpm])
    y = np.zeros(n, dtype=int)

    for start_frac, length, deltas in (
        (0.28, 3, ((0, -3.4), (1, -5.5))),
        (0.49, 4, ((3, 520.0),)),
        (0.68, 2, ((2, 0.85),)),
        (0.84, 3, ((0, -3.0), (3, 460.0))),
    ):
        s = int(start_frac * n)
        e = min(n, s + length)
        for col, delta in deltas:
            X[s:e, col] += delta
        y[s:e] = 1

    return StreamData(
        name=STREAM_SPACECRAFT,
        description=(
            f"Spacecraft orbital telemetry (4 channels, {n} steps, thermal drift near step "
            f"{aging_start}, {int(y.sum())} labeled fault steps)."
        ),
        X=X,
        y=y,
        feature_names=["bus_voltage", "solar_current", "gyro_rate", "reaction_wheel_rpm"],
        timestamps=None,
        seasonal_period=90,
    )


def make_financial_fraud_stream(num_points: int = 900, seed: int = 202) -> StreamData:
    """Generate a deterministic 4-feature payment fraud stream with velocity and takeover bursts."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    cycle = 2.0 * np.pi * t / 48.0
    drift_start = int(0.54 * n)
    drift = np.clip((t - drift_start) / max(35.0, 0.12 * n), 0.0, 1.0)

    amount = np.clip(48.0 + 16.0 * np.sin(cycle) + 8.0 * drift + rng.normal(0.0, 6.5, n), 1.0, None)
    velocity = np.clip(2.2 + 0.8 * np.sin(cycle + 0.4) + rng.normal(0.0, 0.35, n), 0.1, None)
    geo_dist = np.clip(12.0 + 4.0 * np.cos(cycle) + rng.normal(0.0, 3.0, n), 0.0, None)
    risk = np.clip(
        0.18 + 0.04 * np.sin(cycle) + 0.03 * drift + rng.normal(0.0, 0.025, n), 0.01, 0.99
    )

    X = np.column_stack([amount, velocity, geo_dist, risk])
    y = np.zeros(n, dtype=int)

    for start_frac, length, deltas in (
        (0.26, 2, ((0, 340.0), (2, 2400.0))),
        (0.46, 4, ((1, 18.0), (3, 0.65))),
        (0.69, 2, ((0, 410.0), (1, 14.0), (2, 3100.0))),
        (0.85, 3, ((0, 260.0), (3, 0.72))),
    ):
        s = int(start_frac * n)
        e = min(n, s + length)
        for col, delta in deltas:
            X[s:e, col] += delta
        X[s:e, 3] = np.clip(X[s:e, 3], 0.01, 0.99)
        y[s:e] = 1

    return StreamData(
        name=STREAM_FRAUD,
        description=(
            f"Online payment stream (4 features, {n} transactions, spending drift near step "
            f"{drift_start}, {int(y.sum())} labeled fraud events)."
        ),
        X=X,
        y=y,
        feature_names=["amount_usd", "tx_velocity_1h", "geo_distance_km", "merchant_risk"],
        timestamps=None,
        seasonal_period=48,
    )


def make_aiops_logs_stream(num_points: int = 900, seed: int = 303) -> StreamData:
    """Generate a deterministic 4-metric AIOps and server log stream with post-deploy drift."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    cycle = 2.0 * np.pi * t / 48.0
    deploy_step = int(0.55 * n)
    deploy_ramp = np.clip((t - deploy_step) / max(24.0, 0.08 * n), 0.0, 1.0)

    latency = np.clip(
        42.0 + 12.0 * np.sin(cycle) + 10.0 * deploy_ramp + rng.normal(0.0, 3.0, n), 5.0, None
    )
    err_rate = np.clip(
        0.35 + 0.12 * np.sin(cycle) + 0.08 * deploy_ramp + rng.normal(0.0, 0.06, n), 0.0, None
    )
    cpu_util = np.clip(
        38.0 + 14.0 * np.sin(cycle + 0.3) + 12.0 * deploy_ramp + rng.normal(0.0, 2.5, n), 1.0, 100.0
    )
    log_entropy = np.clip(
        1.4 + 0.18 * np.cos(cycle) + 0.15 * deploy_ramp + rng.normal(0.0, 0.08, n), 0.1, None
    )

    X = np.column_stack([latency, err_rate, cpu_util, log_entropy])
    y = np.zeros(n, dtype=int)

    for start_frac, length, deltas in (
        (0.27, 3, ((0, 195.0), (1, 7.5))),
        (0.45, 4, ((3, 2.6), (1, 5.2))),
        (0.71, 3, ((2, 48.0), (0, 160.0))),
        (0.87, 2, ((1, 9.5), (3, 2.4))),
    ):
        s = int(start_frac * n)
        e = min(n, s + length)
        for col, delta in deltas:
            X[s:e, col] += delta
        X[s:e, 2] = np.clip(X[s:e, 2], 1.0, 100.0)
        y[s:e] = 1

    return StreamData(
        name=STREAM_AIOPS,
        description=(
            f"AIOps service telemetry and Drain log entropy (4 metrics, {n} steps, deploy shift "
            f"near step {deploy_step}, {int(y.sum())} labeled incident steps)."
        ),
        X=X,
        y=y,
        feature_names=["req_latency_ms", "error_rate_pct", "cpu_util_pct", "log_template_entropy"],
        timestamps=None,
        seasonal_period=48,
    )


def make_industrial_iot_stream(num_points: int = 900, seed: int = 404) -> StreamData:
    """Generate a deterministic 4-channel industrial turbine stream with bearing wear and faults."""
    n = int(max(300, num_points))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    cycle = 2.0 * np.pi * t / 60.0
    wear_start = int(0.50 * n)
    wear = np.clip((t - wear_start) / max(40.0, 0.16 * n), 0.0, 1.0)

    vibration = np.clip(
        1.8 + 0.35 * np.sin(cycle) + 0.55 * wear + rng.normal(0.0, 0.11, n), 0.1, None
    )
    bearing_temp = 62.0 + 3.5 * np.sin(cycle - 0.5) + 6.5 * wear + rng.normal(0.0, 0.75, n)
    motor_current = np.clip(
        18.5 + 2.4 * np.sin(cycle) + 1.2 * wear + rng.normal(0.0, 0.42, n), 1.0, None
    )
    acoustic = 71.0 + 2.2 * np.cos(cycle) + 2.0 * wear + rng.normal(0.0, 0.65, n)

    X = np.column_stack([vibration, bearing_temp, motor_current, acoustic])
    y = np.zeros(n, dtype=int)

    for start_frac, length, deltas in (
        (0.25, 3, ((0, 3.8), (3, 18.0))),
        (0.47, 4, ((1, 26.0),)),
        (0.67, 3, ((2, 14.5), (0, 2.6))),
        (0.85, 3, ((0, 4.2), (1, 18.0), (3, 21.0))),
    ):
        s = int(start_frac * n)
        e = min(n, s + length)
        for col, delta in deltas:
            X[s:e, col] += delta
        y[s:e] = 1

    return StreamData(
        name=STREAM_IOT,
        description=(
            f"Industrial turbine sensors (4 channels, {n} steps, bearing wear drift near step "
            f"{wear_start}, {int(y.sum())} labeled fault steps)."
        ),
        X=X,
        y=y,
        feature_names=["vibration_rms", "bearing_temp_c", "motor_current_a", "acoustic_db"],
        timestamps=None,
        seasonal_period=60,
    )


def load_domain_stream(stream_name: str, max_points: int = 900) -> StreamData | None:
    """Return a built-in real-world domain preset stream if `stream_name` matches one."""
    builders = {
        STREAM_SPACECRAFT: make_spacecraft_telemetry_stream,
        STREAM_FRAUD: make_financial_fraud_stream,
        STREAM_AIOPS: make_aiops_logs_stream,
        STREAM_IOT: make_industrial_iot_stream,
    }
    builder = builders.get(stream_name)
    return builder(num_points=max_points) if builder is not None else None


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
    "DOMAIN_PRESETS",
    "DOMAIN_PRESETS_BY_ID",
    "DOMAIN_PRESETS_BY_STREAM",
    "STREAM_AIOPS",
    "STREAM_ARRHYTHMIA",
    "STREAM_CREDITCARD",
    "STREAM_CSV",
    "STREAM_FRAUD",
    "STREAM_IOT",
    "STREAM_NYC_TAXI",
    "STREAM_SPACECRAFT",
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
    "load_domain_stream",
    "make_aiops_logs_stream",
    "make_financial_fraud_stream",
    "make_industrial_iot_stream",
    "make_spacecraft_telemetry_stream",
    "make_synthetic_drift_stream",
    "parse_csv_stream",
]
