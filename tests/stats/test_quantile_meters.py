"""Consolidated tests for quantile, EMA/EMV, and periodicity meters in ``pysad.statistics``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pysad.statistics import (
    DDSketchMeter,
    ExponentialMovingAverageMeter,
    ExponentialMovingVarianceMeter,
    KLLMeter,
    OnlinePeriodicityMeter,
    QuantileMeter,
    RelativeErrorQuantileMeter,
)


@pytest.mark.parametrize(
    "factory",
    [
        lambda q: QuantileMeter(q=q),
        lambda q: DDSketchMeter(q=q, relative_accuracy=0.02),
        lambda q: KLLMeter(q=q, k=200, random_state=0),
        lambda q: RelativeErrorQuantileMeter(q=q, k=32, random_state=0),
    ],
    ids=["QuantileMeter", "DDSketchMeter", "KLLMeter", "RelativeErrorQuantileMeter"],
)
def test_quantile_meters_track_distribution(factory) -> None:
    rng = np.random.default_rng(7)
    data = rng.uniform(0.0, 100.0, size=600)

    for q in (0.1, 0.5, 0.9, 0.99):
        meter = factory(q)
        for x in data:
            meter.update(float(x))
        est = meter.get()
        expected = float(np.quantile(data, q))
        assert math.isfinite(est)
        assert abs(est - expected) < 8.0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DDSketchMeter(q=0.95, relative_accuracy=0.02),
        lambda: KLLMeter(q=0.95, k=100, random_state=0),
        lambda: RelativeErrorQuantileMeter(q=0.95, k=24, random_state=0),
    ],
    ids=["DDSketchMeter", "KLLMeter", "RelativeErrorQuantileMeter"],
)
def test_mergeable_quantile_sketches_match_combined_stream(factory) -> None:
    rng = np.random.default_rng(11)
    part_a = rng.normal(10.0, 2.0, size=250)
    part_b = rng.normal(15.0, 2.0, size=250)
    combined = np.concatenate([part_a, part_b])

    m_a, m_b = factory(), factory()
    for x in part_a:
        m_a.update(float(x))
    for x in part_b:
        m_b.update(float(x))
    m_a.merge(m_b)

    expected = float(np.quantile(combined, 0.95))
    assert abs(m_a.get() - expected) < 2.5


def test_ddsketch_remove_and_negative_values() -> None:
    m = DDSketchMeter(q=0.5, relative_accuracy=0.02)
    for x in (-10.0, -5.0, 0.0, 5.0, 10.0):
        m.update(x)
    assert abs(m.get()) < 1.0
    m.remove(-10.0)
    m.remove(-5.0)
    assert m.get() >= 0.0


def test_kll_quantile_method_and_req_hra() -> None:
    kll = KLLMeter(q=0.5, k=100, random_state=0)
    for x in range(1, 201):
        kll.update(float(x))
    assert kll.quantile(0.25) < kll.quantile(0.5) < kll.quantile(0.75)

    req_hra = RelativeErrorQuantileMeter(q=0.95, k=24, high_rank_accuracy=True, random_state=0)
    for x in range(1, 201):
        req_hra.update(float(x))
    assert abs(req_hra.get() - 190.5) < 5.0


def test_ema_and_emv_meters() -> None:
    ema = ExponentialMovingAverageMeter(alpha=0.5)
    emv = ExponentialMovingVarianceMeter(alpha=0.5)
    assert ema.get() == 0.0
    assert emv.get() == 0.0
    for x in (1.0, 3.0, 5.0, 7.0):
        ema.update(x)
        emv.update(x)
    assert 4.0 < ema.get() < 7.0
    assert emv.get() > 0.0

    ema_hl = ExponentialMovingAverageMeter(half_life=5.0)
    emv_hl = ExponentialMovingVarianceMeter(half_life=5.0)
    for x in (1.0, 2.0, 3.0):
        ema_hl.update(x)
        emv_hl.update(x)
    assert math.isfinite(ema_hl.get()) and math.isfinite(emv_hl.get())

    with pytest.raises(ValueError):
        ExponentialMovingAverageMeter(alpha=0.0)
    with pytest.raises(ValueError):
        ExponentialMovingVarianceMeter(alpha=1.5)


def test_online_periodicity_meter_recovers_period() -> None:
    meter = OnlinePeriodicityMeter(window_size=64)
    t = np.arange(160, dtype=np.float64)
    series = np.sin(2.0 * np.pi * t / 12.0)
    for v in series:
        meter.update(float(v))
    assert abs(meter.get() - 12.0) <= 1.0

    with pytest.raises(ValueError):
        OnlinePeriodicityMeter(window_size=2)
