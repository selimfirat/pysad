import math
import pickle

import pytest
from scipy.stats import bernoulli, norm


def test_sprt_tracks_log_likelihood_ratio_without_changing_on_get():
    from pysad.statistics import SPRTMeter

    null = bernoulli(0.4)
    alternative = bernoulli(0.6)
    meter = SPRTMeter(null.logpmf, alternative.logpmf)
    assert meter.get() == 0.0
    assert meter.decision is None
    expected = 0.0
    for value in [1.0, 0.0, 1.0, 1.0, 0.0]:
        expected += alternative.logpmf(value) - null.logpmf(value)
        assert meter.update(value) is meter
        assert isinstance(meter.get(), float)
        assert meter.get() == pytest.approx(expected)
        assert meter.get() == pytest.approx(expected)
        assert meter.decision is None


@pytest.mark.parametrize(("value", "decision"), [(1.0, 1), (0.0, 0)])
def test_sprt_stops_at_first_threshold_and_reset_starts_a_new_test(value, decision):
    from pysad.statistics import SPRTMeter

    meter = SPRTMeter(bernoulli(0.2).logpmf, bernoulli(0.8).logpmf)
    for _ in range(2):
        meter.update(value)
        assert meter.decision is None
    meter.update(value)
    assert meter.decision == decision
    stopped = meter.get()
    for _ in range(10):
        meter.update(1.0 - value)
        assert meter.get() == stopped
        assert meter.decision == decision
    assert meter.reset() is meter
    assert meter.get() == 0.0
    assert meter.decision is None
    meter.update(1.0 - value)
    assert meter.get() == pytest.approx(-stopped / 3)


@pytest.mark.parametrize("boundary", ["lower_threshold", "upper_threshold"])
def test_sprt_accepts_equality_at_asymmetric_thresholds(boundary):
    from pysad.statistics import SPRTMeter

    meter = SPRTMeter(lambda _: 0.0, lambda x: x, alpha=0.1, beta=0.2)
    assert meter.lower_threshold == pytest.approx(math.log(0.2 / 0.9))
    assert meter.upper_threshold == pytest.approx(math.log(0.8 / 0.1))
    # Supply an exact boundary increment without density rounding.
    meter.update(getattr(meter, boundary))
    assert meter.decision == (1 if boundary == "upper_threshold" else 0)


def test_sprt_uses_log_likelihoods_when_densities_underflow():
    from pysad.statistics import SPRTMeter

    meter = SPRTMeter(norm().logpdf, norm(1.0).logpdf)
    meter.update(1000.0)
    assert meter.get() == pytest.approx(999.5)
    assert meter.decision == 1


def test_sprt_pickle_continues_the_same_test():
    from pysad.statistics import SPRTMeter

    meter = SPRTMeter(norm().logpdf, norm(1.0).logpdf)
    meter.update(1.0)
    restored = pickle.loads(pickle.dumps(meter))
    for value in [0.0, 1.0, 2.0]:
        meter.update(value)
        restored.update(value)
        assert restored.get() == meter.get()
        assert restored.decision == meter.decision


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [(0.0, 0.05), (1.0, 0.05), (0.05, 0.0), (0.05, 1.0), (0.5, 0.5), (0.8, 0.3)],
)
def test_sprt_rejects_error_rates_that_invalidate_the_test(alpha, beta):
    from pysad.statistics import SPRTMeter

    with pytest.raises(ValueError):
        SPRTMeter(norm().logpdf, norm(1.0).logpdf, alpha=alpha, beta=beta)
