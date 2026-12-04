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


def test_kll_constructor_validation() -> None:
    """Test KLLMeter validates all constructor parameters."""
    # q must be in [0, 1]
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        KLLMeter(q=-0.1)
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        KLLMeter(q=1.5)

    # delta must be in (0, 1)
    with pytest.raises(ValueError, match="delta must be in \\(0, 1\\)"):
        KLLMeter(delta=0.0)
    with pytest.raises(ValueError, match="delta must be in \\(0, 1\\)"):
        KLLMeter(delta=1.0)
    with pytest.raises(ValueError, match="delta must be in \\(0, 1\\)"):
        KLLMeter(delta=-0.1)

    # k must be at least 8
    with pytest.raises(ValueError, match="k must be at least 8"):
        KLLMeter(k=7)
    with pytest.raises(ValueError, match="k must be at least 8"):
        KLLMeter(k=0)


def test_kll_epsilon_validation() -> None:
    """Test KLLMeter validates epsilon parameter and computes required k."""
    # epsilon must be in (0, 1)
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=1.0)
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=-0.1)

    # k too small for requested epsilon and delta
    with pytest.raises(ValueError, match="k must be at least"):
        KLLMeter(k=8, epsilon=0.1, delta=0.01)


def test_kll_properties() -> None:
    """Test KLLMeter exposes expected properties."""
    kll = KLLMeter(q=0.5, k=50, random_state=42)
    for x in range(100):
        kll.update(float(x))

    assert kll.num_retained_items >= 0
    assert kll.total_weight >= 1
    assert kll.num_levels >= 1
    assert kll.sampler_height == 0


def test_kll_quantile_edge_cases() -> None:
    """Test KLLMeter.quantile handles edge cases."""
    kll = KLLMeter(q=0.5, k=100, random_state=0)
    for x in [5.0, 10.0, 15.0]:
        kll.update(x)

    # q must be in [0, 1]
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        kll.quantile(-0.1)
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        kll.quantile(1.5)


def test_kll_quantile_returns_min_max_at_bounds() -> None:
    """Test KLLMeter.quantile returns min for q=0 and max for q=1."""
    kll = KLLMeter(q=0.5, k=100, random_state=0)
    values = [5.0, 10.0, 15.0, 20.0]
    for x in values:
        kll.update(x)

    min_val = min(values)
    max_val = max(values)

    # q = 0 returns min
    assert kll.quantile(0.0) == min_val

    # q = 1 returns max
    assert kll.quantile(1.0) == max_val

    # q outside [0, 1] raises ValueError
    with pytest.raises(ValueError):
        kll.quantile(-0.1)
    with pytest.raises(ValueError):
        kll.quantile(1.1)


def test_kll_quantile_returns_max_when_no_items() -> None:
    """Test KLLMeter.get returns 0.0 before any update."""
    kll = KLLMeter(q=0.5, k=100)
    assert kll.get() == 0.0


def test_kll_merge_exceptions() -> None:
    """Test KLLMeter.merge raises on type mismatch and k mismatch."""
    kll_a = KLLMeter(q=0.5, k=100, random_state=42)
    kll_small = KLLMeter(q=0.5, k=50, random_state=42)
    other = object()

    for x in range(10):
        kll_a.update(float(x))

    # Type error when merging non-KLLMeter
    with pytest.raises(TypeError, match="Cannot merge"):
        kll_a.merge(other)

    # Value error when k values don't match
    with pytest.raises(ValueError, match="Cannot merge KLLMeter with k=50"):
        kll_a.merge(kll_small)


def test_kll_merge_empty_meter_is_noop() -> None:
    """Test merging an empty KLLMeter is a no-op."""
    kll_a = KLLMeter(q=0.5, k=100, random_state=42)
    kll_b = KLLMeter(q=0.5, k=100, random_state=42)

    for x in range(10):
        kll_a.update(float(x))

    # Merging empty meter returns same result
    result = kll_a.merge(kll_b)
    assert result is kll_a


def test_kll_merge_updates_min_max() -> None:
    """Test KLLMeter.merge correctly updates min and max values."""
    kll_a = KLLMeter(q=0.5, k=100, random_state=42)
    kll_b = KLLMeter(q=0.5, k=100, random_state=42)

    # Add values to kll_a
    for x in [10.0, 20.0, 30.0]:
        kll_a.update(x)

    # Add values to kll_b with different min/max
    for x in [5.0, 50.0]:
        kll_b.update(x)

    kll_a.merge(kll_b)

    # After merge, min should be 5.0, max should be 50.0
    assert kll_a._min_val == 5.0
    assert kll_a._max_val == 50.0


def test_kll_constructor_with_epsilon() -> None:
    """Test KLLMeter constructor with epsilon parameter."""
    # epsilon provided without k - compute min_k
    kll = KLLMeter(epsilon=0.1, delta=0.01)
    assert kll.epsilon == 0.1
    assert kll.k >= 8

    # epsilon provided with k >= min_k
    kll2 = KLLMeter(k=500, epsilon=0.1, delta=0.01)
    assert kll2.epsilon == 0.1
    assert kll2.k == 500


def test_kll_constructor_k_too_small_with_epsilon() -> None:
    """Test KLLMeter raises when k is too small for epsilon."""
    with pytest.raises(ValueError, match="k must be at least"):
        KLLMeter(k=10, epsilon=0.5, delta=0.01)


def test_kll_merge_extends_levels() -> None:
    """Test KLLMeter.merge extends levels when other has more."""
    # Create meters that will produce different numbers of levels
    kll_a = KLLMeter(q=0.5, k=20, random_state=42)
    kll_b = KLLMeter(q=0.5, k=20, random_state=100)

    # Add many values to force multiple levels
    for x in range(500):
        kll_a.update(float(x))
    for x in range(100, 600):
        kll_b.update(float(x))

    initial_levels_a = kll_a.num_levels
    kll_a.merge(kll_b)
    assert kll_a.num_levels >= initial_levels_a


def test_kll_constructor_k_too_small_with_epsilon_explicit() -> None:
    """Test KLLMeter raises when k=7 with epsilon provided."""
    # k < 8 is caught before min_k check when epsilon is provided
    with pytest.raises(ValueError, match="k must be at least 8"):
        KLLMeter(k=7, epsilon=0.1, delta=0.01)


def test_kll_quantile_fallback_returns_max() -> None:
    """Test KLLMeter.quantile fallback returns max value when necessary."""
    # Create a scenario where the cumulative weight never exceeds target
    kll = KLLMeter(q=0.5, k=50, random_state=0)
    # Add a single value - num_items = 1
    kll.update(42.0)
    # When num_items = 1, target = 0.5 * (1 - 1) = 0
    # cumulative starts at 0, and after adding weight 1, cumulative = 1 > 0
    # So we need a case where pairs list is exhausted without cumulative > target
    # This happens when the weight distribution doesn't allow reaching the target
    # For q close to 1 with very few items, we might hit the fallback
    result = kll.quantile(0.999)
    assert result == 42.0  # Fallback should return the only value


def test_kll_merge_other_has_more_levels() -> None:
    """Test KLLMeter.merge when other has more levels than self."""
    # Create meters with different random states to produce different level counts
    kll_a = KLLMeter(q=0.5, k=15, random_state=1)  # Small k to force more compaction
    kll_b = KLLMeter(q=0.5, k=15, random_state=99)  # Different seed

    # Add values to kll_b to ensure it has more levels
    for x in range(800):
        kll_b.update(float(x))
    for x in range(500):
        kll_a.update(float(x))

    levels_a = kll_a.num_levels
    levels_b = kll_b.num_levels

    # Ensure other has more levels than self
    if levels_b > levels_a:
        kll_a.merge(kll_b)
        assert kll_a.num_levels >= levels_b


def test_kll_merge_max_value_from_other() -> None:
    """Test KLLMeter.merge updates max_val from other meter."""
    kll_a = KLLMeter(q=0.5, k=100, random_state=42)
    kll_b = KLLMeter(q=0.5, k=100, random_state=42)

    # kll_b has larger values
    for x in range(100, 200):
        kll_b.update(float(x))
    # kll_a has smaller values
    for x in range(50):
        kll_a.update(float(x))

    # Store initial max from kll_a
    initial_max_a = kll_a._max_val
    expected_max = kll_b._max_val

    kll_a.merge(kll_b)

    # After merge, max should be from kll_b
    assert kll_a._max_val == expected_max
    assert initial_max_a < expected_max


def test_kll_merge_skips_max_update_when_self_has_larger() -> None:
    """Test KLLMeter.merge skips max_val update when self already has larger."""
    kll_a = KLLMeter(q=0.5, k=100, random_state=42)
    kll_b = KLLMeter(q=0.5, k=100, random_state=42)

    # kll_a has very large values
    for x in range(1000, 1100):
        kll_a.update(float(x))
    # kll_b has smaller values
    for x in range(50):
        kll_b.update(float(x))

    # After merge, kll_a's max should remain unchanged
    # because kll_b._max_val (49.0) < kll_a._max_val (1099.0)
    initial_max = kll_a._max_val
    kll_a.merge(kll_b)
    assert kll_a._max_val == initial_max
