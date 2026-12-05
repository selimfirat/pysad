import pytest

from pysad.statistics import CountMinSketchStatistic, HyperLogLogStatistic
from pysad.statistics.running_statistic import RunningStatistic

SEED = 42


def test_count_min_sketch_estimates_recent_value():
    meter = CountMinSketchStatistic()
    for _ in range(7):
        meter.update("x")
    # Repeating one value hits the same counters, so the estimate is exact.
    assert meter.get() == 7.0

    meter.update("y")
    assert meter.get() >= 1.0


def test_count_min_sketch_invalid_width_and_depth_raise_value_error():
    with pytest.raises(ValueError, match="width must be a positive integer"):
        CountMinSketchStatistic(width=0)
    with pytest.raises(ValueError, match="width must be a positive integer"):
        CountMinSketchStatistic(width=-3)
    with pytest.raises(ValueError, match="depth must be a positive integer"):
        CountMinSketchStatistic(depth=0)


def test_count_min_sketch_merge_combines_counts():
    first = CountMinSketchStatistic(random_state=SEED)
    second = CountMinSketchStatistic(random_state=SEED)
    for _ in range(5):
        first.update("a")
    for _ in range(3):
        second.update("a")
    for _ in range(2):
        second.update("b")
    first.merge(second)
    # second stays unchanged.
    assert second.get() >= 2.0
    first.update("a")
    # Merged sketch counts five plus three plus one occurrences of "a".
    assert first.get() >= 9.0


def test_count_min_sketch_merge_incompatible_raises():
    first = CountMinSketchStatistic(width=10, depth=2, random_state=SEED)
    second = CountMinSketchStatistic(width=20, depth=2, random_state=SEED)
    with pytest.raises(ValueError):
        first.merge(second)


def test_count_min_sketch_merge_invalid_type_raises_type_error():
    meter = CountMinSketchStatistic()
    with pytest.raises(TypeError, match="Cannot merge"):
        meter.merge("invalid_object")


def test_hyperloglog_cardinality_estimate():
    meter = HyperLogLogStatistic()
    values = [f"item-{i}" for i in range(1_000)]
    for value in values:
        meter.update(value)
    # precision 14 has about 0.8% standard error, so 1000 distinct values stay near 1000.
    assert 900.0 <= meter.get() <= 1_100.0


def test_hyperloglog_duplicates_kept_low():
    meter = HyperLogLogStatistic()
    for _ in range(1_000):
        meter.update("only-one")
    # One distinct value stays near one and never grows to the stream length.
    assert 1.0 <= meter.get() <= 10.0


def test_hyperloglog_invalid_precision_raise_value_error():
    with pytest.raises(ValueError, match="precision must be between 4 and 18"):
        HyperLogLogStatistic(precision=3)
    with pytest.raises(ValueError, match="precision must be between 4 and 18"):
        HyperLogLogStatistic(precision=19)


def test_hyperloglog_merge_combines_cardinality():
    first = HyperLogLogStatistic()
    second = HyperLogLogStatistic()
    for i in range(500):
        first.update(f"a-{i}")
    for i in range(500):
        second.update(f"b-{i}")
    before_first = first.get()
    before_second = second.get()
    first.merge(second)
    assert first.get() >= before_first
    assert first.get() >= before_second
    assert first.get() <= 1_200.0
    # second stays unchanged.
    assert second.get() == before_second


def test_hyperloglog_merge_mismatched_precision_raises():
    first = HyperLogLogStatistic(precision=8)
    second = HyperLogLogStatistic(precision=12)
    with pytest.raises(ValueError):
        first.merge(second)


def test_hyperloglog_merge_invalid_type_raises_type_error():
    meter = HyperLogLogStatistic()
    with pytest.raises(TypeError, match="Cannot merge"):
        meter.merge("invalid_object")


def test_statistics_do_not_support_removal():
    for meter in (CountMinSketchStatistic(), HyperLogLogStatistic()):
        with pytest.raises(TypeError, match="does not support remove"):
            RunningStatistic(type(meter), window_size=5)
