import numpy as np
import pytest

from pysad.statistics import AbsStatistic, MaxMeter, MinMeter, RunningStatistic


def test_stats_with_batch_numpy():
    import numpy as np

    from pysad.statistics import (
        AverageMeter,
        CountMeter,
        MaxMeter,
        MedianMeter,
        MinMeter,
        SumMeter,
        SumSquaresMeter,
        VarianceMeter,
    )
    from pysad.utils import fix_seed

    fix_seed(61)

    num_items = 100
    stat_classes = {
        AverageMeter: np.mean,
        CountMeter: len,
        MaxMeter: np.max,
        MedianMeter: np.median,
        MinMeter: np.min,
        SumMeter: np.sum,
        SumSquaresMeter: lambda x: np.sum(x**2),
        VarianceMeter: np.var,
    }

    for stat_cls, val in stat_classes.items():
        rm_kwargs = {"keep_values": True} if stat_cls in (MaxMeter, MinMeter) else {}
        stat = stat_cls(**rm_kwargs)
        abs_stat = AbsStatistic(stat_cls, **rm_kwargs)
        window_size = 25
        running_stat = RunningStatistic(stat_cls, window_size=window_size)

        arr = np.random.rand(num_items)
        prev_value = 0.0
        for i in range(arr.shape[0]):
            num = arr[i]
            stat.update(num)
            abs_stat.update(num)
            running_stat.update(num)

            if i > 1:  # for variance meter.
                assert np.isclose(stat.get(), val(arr[: i + 1]))
                assert np.isclose(running_stat.get(), val(arr[max(0, i - window_size + 1) : i + 1]))
                assert np.isclose(abs(stat.get()), abs_stat.get())

            stat.remove(num)
            abs_stat.remove(num)

            if i > 1:
                assert np.isclose(stat.get(), prev_value)
                assert np.isclose(abs_stat.get(), abs(prev_value))

            stat.update(num)
            abs_stat.update(num)

            prev_value = stat.get()


def test_running_statistic_passes_kwargs():
    import numpy as np

    from pysad.statistics import AverageMeter

    class ScaledAverage(AverageMeter):
        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = scale

        def get(self):
            return self.scale * super().get()

    stat = RunningStatistic(ScaledAverage, window_size=2, scale=3.0)
    assert stat.statistic.scale == 3.0

    for num in [1.0, 2.0, 4.0]:
        stat.update(num)

    assert np.isclose(stat.get(), 3.0 * (2.0 + 4.0) / 2)


def test_variance_meter_is_zero_on_a_constant_stream():
    """#224: the sum-of-squares formula went negative here, from three instances of 0.1."""
    from pysad.statistics import VarianceMeter

    for value in [0.1, 316551.4375]:
        stat = VarianceMeter()
        for _ in range(100):
            assert stat.update(value).get() == 0.0


def test_variance_meter_keeps_precision_on_large_values():
    import numpy as np

    from pysad.statistics import VarianceMeter

    arr = 1e9 + np.arange(10, dtype=np.float64)
    stat = VarianceMeter()
    for num in arr:
        stat.update(num)

    assert np.isclose(stat.get(), np.var(arr), rtol=1e-12)


def test_running_variance_is_not_negative_when_the_window_turns_constant():
    import numpy as np

    from pysad.statistics import VarianceMeter

    window_size = 5
    running_stat = RunningStatistic(VarianceMeter, window_size=window_size)
    arr = np.concatenate([[3.7, 1e3, -2.2], np.full(20, 0.1)])
    for i, num in enumerate(arr):
        variance = running_stat.update(num).get()
        assert variance >= 0.0
        assert np.isclose(variance, np.var(arr[max(0, i - window_size + 1) : i + 1]), atol=1e-9)


def test_variance_meter_restarts_after_removing_every_value():
    from pysad.statistics import VarianceMeter

    stat = VarianceMeter()
    stat.update(3.0).update(5.0)
    stat.remove(3.0).remove(5.0)
    stat.update(1.0).update(2.0)

    assert stat.get() == 0.25


def test_median_meter_matches_numpy_after_random_updates_and_removals():
    import numpy as np
    import pytest

    from pysad.statistics import MedianMeter
    from pysad.utils import fix_seed

    fix_seed(61)

    meter = MedianMeter()
    values = np.random.rand(200).tolist()
    active: list[float] = []

    for val in values[:50]:
        meter.update(val)
        active.append(val)
        assert np.isclose(meter.get(), np.median(active))

    for val in values[50:150]:
        meter.update(val)
        active.append(val)
        if len(active) > 5 and np.random.rand() > 0.5:
            remove_idx = int(np.random.randint(0, len(active)))
            to_remove = active.pop(remove_idx)
            meter.remove(to_remove)

        assert np.isclose(meter.get(), np.median(active))

    while len(active) > 1:
        to_remove = active.pop(0)
        meter.remove(to_remove)
        assert np.isclose(meter.get(), np.median(active))

    with pytest.raises(ValueError):
        meter.remove(999999.0)


def test_median_meter_custom_thresholds():
    import numpy as np

    from pysad.statistics import MedianMeter

    meter = MedianMeter(high_threshold=10, low_threshold=5)
    active: list[float] = []

    inputs = [12.0, 5.0, 7.0, 3.0, 19.0, 8.0, 2.0, 15.0, 1.0, 10.0, 14.0, 6.0, 9.0, 4.0, 11.0]

    # Cross high_threshold (10) going up
    for val in inputs:
        meter.update(val)
        active.append(val)
        assert np.isclose(meter.get(), np.median(active))

    with pytest.raises(ValueError):
        meter.remove(999999.0)

    # Cross low_threshold (5) going down
    to_remove = [5.0, 19.0, 1.0, 15.0, 8.0, 14.0, 6.0, 2.0, 10.0, 7.0, 3.0, 12.0]
    for val in to_remove:
        meter.remove(val)
        active.remove(val)
        assert np.isclose(meter.get(), np.median(active))

    assert len(active) == 3

    # Cross high_threshold (10) going up a second time
    more_inputs = [20.0, 25.0, 22.0, 18.0, 30.0, 28.0, 26.0, 24.0, 21.0, 23.0]
    for val in more_inputs:
        meter.update(val)
        active.append(val)
        assert np.isclose(meter.get(), np.median(active))

    # Cross low_threshold (5) going down a second time
    for val in list(active)[:-2]:
        meter.remove(val)
        active.remove(val)
        assert np.isclose(meter.get(), np.median(active))


@pytest.mark.parametrize("window_size", [100, 1000, 1500])
def test_running_median_matches_numpy_on_streams(window_size):
    import numpy as np

    from pysad.statistics import MedianMeter
    from pysad.statistics.running_statistic import RunningStatistic

    rng = np.random.default_rng(385)
    for name, stream in _streams(rng).items():
        running_stat = RunningStatistic(MedianMeter, window_size=window_size)
        window = []
        for i, num in enumerate(stream):
            running_stat.update(num)
            window.append(num)
            if len(window) > window_size:
                window.pop(0)
            assert np.isclose(running_stat.get(), np.median(window)), (name, i)


@pytest.mark.parametrize(
    ("meter_cls", "expected", "to_remove"),
    [(MaxMeter, 7.5, 7.5), (MinMeter, -1.0, -1.0)],
    ids=["MaxMeter", "MinMeter"],
)
def test_extremum_meter_without_values_rejects_removal(meter_cls, expected, to_remove):
    meter = meter_cls()
    assert not meter.keep_values
    for num in [3.0, -1.0, 7.5, 2.0]:
        meter.update(num)

    assert meter.get() == expected
    with pytest.raises(ValueError, match="keeps no values"):
        meter.remove(to_remove)
    with pytest.raises(TypeError, match="does not support remove"):
        RunningStatistic(meter_cls, window_size=5, keep_values=False)


def _streams(rng):
    return {
        "uniform": rng.random(400),
        "ties": rng.integers(0, 3, size=400).astype(np.float64),
        "increasing": np.arange(400, dtype=np.float64),
        "decreasing": np.arange(400, 0, -1, dtype=np.float64),
    }


@pytest.mark.parametrize(
    ("meter_cls", "reference_fn"),
    [(MaxMeter, max), (MinMeter, min)],
    ids=["MaxMeter", "MinMeter"],
)
def test_extremum_meter_arbitrary_removal_and_missing_value_raises(meter_cls, reference_fn):
    rng = np.random.default_rng(385)
    meter = meter_cls(keep_values=True)
    values = []
    for _ in range(300):
        if values and rng.random() < 0.45:
            meter.remove(values.pop(rng.integers(len(values))))
        else:
            num = float(rng.integers(0, 5))
            values.append(num)
            meter.update(num)
        if values:
            assert meter.get() == reference_fn(values)

    with pytest.raises(ValueError):
        meter.remove(10.0)
