"""Autodiscovered tests for streaming drift and change-point meters in ``pysad.statistics``."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pytest

import pysad.statistics
from pysad.statistics import (
    ADWINMeter,
    CUSUMMeter,
    DDMMeter,
    EDDMMeter,
    EWMAControlChartMeter,
    FHDDMSAddMeter,
    FHDDMSMeter,
    GeometricMovingAverageMeter,
    HDDMAMeter,
    HDDMWMeter,
    KSWINMeter,
    PageHinkleyMeter,
)

_BINARY_DRIFT_METERS = {
    "DDMMeter",
    "EDDMMeter",
    "FHDDMMeter",
    "FHDDMSMeter",
    "FHDDMSAddMeter",
    "HDDMAMeter",
    "HDDMWMeter",
}

_DRIFT_PARAMS: dict[str, dict[str, Any]] = {
    "ADWINMeter": {"delta": 0.01},
    "DDMMeter": {"min_num_items": 30},
    "EDDMMeter": {"min_num_errors": 30},
    "FHDDMMeter": {"window_size": 25},
    "FHDDMSMeter": {"short_window_size": 25, "long_window_size": 100},
    "FHDDMSAddMeter": {"short_window_size": 25, "stack_size": 4},
    "HDDMAMeter": {},
    "HDDMWMeter": {},
    "KSWINMeter": {"window_size": 40, "stat_size": 15, "alpha": 0.01, "random_state": 0},
    "PageHinkleyMeter": {"min_instances": 20, "delta": 0.005, "threshold": 20.0},
}


def _drift_classes() -> list[tuple[str, type[Any]]]:
    return [
        (name, getattr(pysad.statistics, name))
        for name in pysad.statistics.__all__
        if inspect.isclass(getattr(pysad.statistics, name))
        and hasattr(getattr(pysad.statistics, name), "drift_detected")
    ]


DRIFT_CLASSES = _drift_classes()
DRIFT_IDS = [name for name, _ in DRIFT_CLASSES]


def _make_drift_meter(name: str, cls: type[Any]) -> Any:
    return cls(**_DRIFT_PARAMS.get(name, {}))


@pytest.mark.parametrize(("name", "cls"), DRIFT_CLASSES, ids=DRIFT_IDS)
def test_drift_meter_quiet_on_stationary_stream(name: str, cls: type[Any]) -> None:
    meter = _make_drift_meter(name, cls)
    rng = np.random.default_rng(0)
    if name in _BINARY_DRIFT_METERS:
        values = (rng.random(120) < 0.05).astype(float)
    else:
        values = rng.normal(0.0, 0.05, size=120)

    drifts = 0
    for v in values:
        meter.update(float(v))
        if meter.drift_detected:
            drifts += 1
        assert math.isfinite(float(meter.get()))
    assert drifts <= 2


@pytest.mark.parametrize(("name", "cls"), DRIFT_CLASSES, ids=DRIFT_IDS)
def test_drift_meter_detects_abrupt_shift(name: str, cls: type[Any]) -> None:
    meter = _make_drift_meter(name, cls)
    rng = np.random.default_rng(1)
    if name == "EDDMMeter":
        stream = [1.0 if i % 15 == 0 else 0.0 for i in range(450)] + [
            1.0 if i % 2 == 0 else 0.0 for i in range(250)
        ]
    elif name in _BINARY_DRIFT_METERS:
        stream = (rng.random(120) < 0.05).astype(float).tolist() + (rng.random(150) < 0.75).astype(
            float
        ).tolist()
    else:
        stream = rng.normal(0.0, 0.2, size=120).tolist() + rng.normal(8.0, 0.2, size=150).tolist()

    detected_at = []
    for i, v in enumerate(stream):
        meter.update(float(v))
        if meter.drift_detected:
            detected_at.append(i)

    assert detected_at, f"{name} did not detect abrupt shift"
    assert any(i >= 100 for i in detected_at)


def test_control_chart_cusum_and_gma_detect_mean_shift() -> None:
    cusum = CUSUMMeter(delta=0.5, threshold=5.0)
    ewma = EWMAControlChartMeter(alpha=0.2, threshold=3.0)
    gma = GeometricMovingAverageMeter(alpha=0.2, threshold=3.0)

    rng = np.random.default_rng(0)
    baseline = rng.uniform(0.05, 0.25, size=50)
    shifted = rng.uniform(5.0, 5.5, size=50)

    for v in baseline:
        cusum.update(float(v))
        ewma.update(float(v))
        gma.update(float(v))
    base_scores = (cusum.get(), ewma.get(), gma.get())

    for v in shifted:
        cusum.update(float(v))
        ewma.update(float(v))
        gma.update(float(v))
    shift_scores = (cusum.get(), ewma.get(), gma.get())

    assert all(math.isfinite(s) for s in (*base_scores, *shift_scores))
    assert shift_scores[0] > base_scores[0]
    assert shift_scores[1] > base_scores[1]
    assert shift_scores[2] > base_scores[2]


def test_drift_meter_specific_modes_and_validation() -> None:
    for cls in (HDDMAMeter, HDDMWMeter):
        m = cls(two_sided=True)
        for v in [1.0] * 40 + [0.0] * 40:
            m.update(v)
        assert math.isfinite(m.get())

    adwin = ADWINMeter(delta=0.002)
    for v in [0.0] * 100 + [10.0] * 100:
        adwin.update(v)
    assert adwin.get() > 5.0

    with pytest.raises(ValueError):
        ADWINMeter(delta=0.0)
    with pytest.raises(ValueError):
        KSWINMeter(window_size=10, stat_size=10)
    with pytest.raises(ValueError):
        FHDDMSMeter(short_window_size=50, long_window_size=25)
    with pytest.raises(ValueError):
        FHDDMSAddMeter(short_window_size=0)
    with pytest.raises(ValueError):
        PageHinkleyMeter(threshold=-1.0)
    with pytest.raises(ValueError):
        CUSUMMeter(threshold=0.0)
    with pytest.raises(ValueError):
        DDMMeter(warning_level=3.0, drift_level=2.0)
    with pytest.raises(ValueError):
        EDDMMeter(warning_threshold=0.5, drift_threshold=0.9)
    with pytest.raises(ValueError):
        EWMAControlChartMeter(std=0.0)
    with pytest.raises(ValueError):
        EWMAControlChartMeter(alpha=0.0)
    with pytest.raises(ValueError):
        EWMAControlChartMeter(alpha=1.5)
    with pytest.raises(ValueError):
        EWMAControlChartMeter(threshold=0.0)
