"""Tests for the KLL streaming quantile sketch (``pysad.statistics.kll``).

These tests target the branches the shared contract suites do not reach:
constructor validation with both ``k`` and ``epsilon``, the odd-length
boundary retention paths in compaction, an empty-sketch quantile, and the
``merge`` min/max / level-growth paths.
"""

from __future__ import annotations

import random

import pytest

from pysad.statistics import KLLMeter

SEED = 1
NUM_UPDATES = 1000


def test_constructor_defaults():
    meter = KLLMeter()
    assert meter.q == 0.5
    assert meter.k == 200
    assert meter.epsilon > 0.0
    assert meter.delta == 0.01
    assert meter.num_items == 0
    assert meter.num_retained_items == 0
    assert meter.total_weight == 0
    assert meter.num_levels == 1
    assert meter.sampler_height == 0


def test_constructor_q_out_of_range_raises():
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        KLLMeter(q=-0.1)
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        KLLMeter(q=1.1)


def test_constructor_delta_out_of_range_raises():
    with pytest.raises(ValueError, match="delta must be in \\(0, 1\\)"):
        KLLMeter(delta=0.0)
    with pytest.raises(ValueError, match="delta must be in \\(0, 1\\)"):
        KLLMeter(delta=1.0)


def test_constructor_k_below_minimum_raises():
    with pytest.raises(ValueError, match="k must be at least 8"):
        KLLMeter(k=4)


def test_constructor_epsilon_out_of_range_raises():
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=1.0)
    with pytest.raises(ValueError, match="epsilon must be in \\(0, 1\\)"):
        KLLMeter(epsilon=1.5)


def test_constructor_epsilon_computes_capacity():
    meter = KLLMeter(epsilon=0.05, delta=0.01)
    assert meter.k >= 8
    assert meter.epsilon == 0.05


def test_constructor_epsilon_with_small_k_raises():
    with pytest.raises(ValueError, match="k must be at least 8"):
        KLLMeter(epsilon=0.05, k=4)


def test_constructor_epsilon_below_required_capacity_raises():
    # epsilon=0.5 requires a capacity of 12 with delta=0.01, so k=8 is too small.
    with pytest.raises(ValueError, match="k must be at least 12"):
        KLLMeter(epsilon=0.5, k=8, delta=0.01)


def test_constructor_epsilon_with_valid_k():
    meter = KLLMeter(epsilon=0.05, k=200, delta=0.01)
    assert meter.k == 200
    assert meter.epsilon == 0.05


def test_update_returns_self_and_tracks_values():
    meter = KLLMeter(random_state=SEED)
    returned = meter.update(3.0)
    assert returned is meter
    assert meter.num_items == 1
    assert meter.total_weight == 1


def test_compaction_odd_length_covers_both_boundary_branches():
    meter = KLLMeter(k=200, random_state=SEED)
    rng = random.Random(SEED)
    for _ in range(NUM_UPDATES):
        meter.update(rng.gauss(0.0, 1.0))
    value = meter.get()
    assert isinstance(value, float)
    # The sketch keeps memory bounded independent of stream length.
    assert meter.num_retained_items <= 3 * meter.k


def test_quantile_empty_meter_returns_zero():
    meter = KLLMeter()
    assert meter.quantile(0.5) == 0.0
    assert meter.get() == 0.0


def test_quantile_boundaries_return_min_and_max():
    meter = KLLMeter(random_state=SEED)
    for value in [5.0, 1.0, 9.0, 3.0]:
        meter.update(value)
    assert meter.quantile(0.0) == 1.0
    assert meter.quantile(1.0) == 9.0


def test_quantile_out_of_range_raises():
    meter = KLLMeter()
    meter.update(1.0)
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        meter.quantile(-0.1)
    with pytest.raises(ValueError, match="q must be in \\[0, 1\\]"):
        meter.quantile(1.1)


def test_quantile_estimates_median_of_constant_stream():
    meter = KLLMeter(random_state=SEED)
    for _ in range(50):
        meter.update(0.0)
    assert meter.get() == 0.0
    assert meter.quantile(0.5) == 0.0


def test_merge_empty_other_leaves_self_unchanged():
    first = KLLMeter(random_state=SEED)
    for value in [1.0, 2.0, 3.0]:
        first.update(value)
    second = KLLMeter(random_state=SEED)
    before = first.get()
    first.merge(second)
    assert first.get() == before
    assert first.num_items == 3


def test_merge_grows_levels_when_other_is_deeper():
    # k=8 makes compaction create several levels quickly.
    first = KLLMeter(k=8, random_state=SEED)
    first.update(1.0)
    second = KLLMeter(k=8, random_state=SEED)
    rng = random.Random(SEED)
    for _ in range(200):
        second.update(rng.gauss(0.0, 1.0))
    assert second.num_levels > first.num_levels
    first.merge(second)
    assert first.num_levels == second.num_levels
    assert first.num_items == 1 + second.num_items


def test_merge_updates_min_and_max():
    low = KLLMeter(k=8, random_state=SEED)
    for value in [5.0, 6.0, 7.0]:
        low.update(value)
    high = KLLMeter(k=8, random_state=SEED)
    for value in [1.0, 2.0, 9.0]:
        high.update(value)
    low.merge(high)
    assert low.quantile(0.0) == 1.0
    assert low.quantile(1.0) == 9.0


def test_merge_rejects_invalid_type():
    meter = KLLMeter()
    with pytest.raises(TypeError, match="Cannot merge"):
        meter.merge("not_a_meter")


def test_merge_rejects_mismatched_capacity():
    first = KLLMeter(k=200, random_state=SEED)
    second = KLLMeter(k=50, random_state=SEED)
    with pytest.raises(ValueError, match="capacities must match"):
        first.merge(second)


def test_random_state_is_reproducible():
    data = [random.Random(7).gauss(0.0, 1.0) for _ in range(100)]
    first = KLLMeter(random_state=SEED)
    second = KLLMeter(random_state=SEED)
    for value in data:
        first.update(value)
        second.update(value)
    assert first.get() == second.get()
