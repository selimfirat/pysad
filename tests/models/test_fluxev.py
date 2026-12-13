"""Dedicated tests for the FluxEV decision-capable detector.

Covers constructor validation, the zero-score warm-up, the threshold_
lifecycle around conformal calibration, the degenerate no-peaks branch,
the period=None mode, score_partial immutability, decision parity, and
batch / partial score parity.
"""

import math

import numpy as np
import pytest

from pysad.models import FluxEV

WINDOW_SIZE = 2
CALIBRATION_SIZE = 5


def _model(**kwargs):
    params = dict(window_size=WINDOW_SIZE, period=None, calibration_size=CALIBRATION_SIZE)
    params.update(kwargs)
    return FluxEV(**params)


def test_constructor_rejects_invalid_window_size():
    """window_size must be at least one."""
    for window_size in (0, -1, -5):
        with pytest.raises(ValueError, match="window_size"):
            FluxEV(window_size=window_size)


def test_constructor_rejects_invalid_period_drift_num_periods():
    """With a period set, num_periods must be at least two and drift must be in range."""
    with pytest.raises(ValueError, match="num_periods"):
        FluxEV(period=4, num_periods=1)
    with pytest.raises(ValueError, match="num_periods"):
        FluxEV(period=4, num_periods=0)
    with pytest.raises(ValueError, match="drift"):
        FluxEV(period=4, drift=-1)
    with pytest.raises(ValueError, match="drift"):
        FluxEV(period=4, drift=4)
    # Without a period these parameters are ignored.
    FluxEV(period=None, num_periods=1, drift=100)


def test_constructor_rejects_invalid_alpha_risk():
    """alpha must be in (0, 1] and risk must be in (0, 0.02)."""
    for alpha in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            FluxEV(alpha=alpha)
    for risk in (0.0, -0.001, 0.02, 0.05):
        with pytest.raises(ValueError, match="risk"):
            FluxEV(risk=risk)


def test_warmup_scores_are_zero_and_threshold_is_infinite():
    """During the warm-up every score is 0.0 and threshold_ stays infinite."""
    model = _model(window_size=3, calibration_size=10)
    scores = [model.fit_score_partial(np.array([1.0])) for _ in range(8)]
    assert scores[: 2 * 3] == [0.0] * (2 * 3)
    assert model.threshold_ == math.inf


def test_threshold_becomes_finite_after_calibration():
    """threshold_ is infinite while calibration collects its points, then finite."""
    model = _model(calibration_size=CALIBRATION_SIZE)
    for _ in range(8):
        assert model.threshold_ == math.inf
        model.fit_score_partial(np.array([1.0]))
    assert model.threshold_ == math.inf
    model.fit_score_partial(np.array([1.0]))
    assert model.threshold_ < math.inf
    assert model.threshold_ >= 0.0


def test_degenerate_no_peaks_falls_back_to_initial_threshold():
    """A constant stream has no peaks, so the threshold stays at the calibrated value."""
    model = _model(calibration_size=CALIBRATION_SIZE)
    for _ in range(12):
        model.fit_score_partial(np.array([1.0]))
    assert model.threshold_ == 0.0


def test_predict_partial_agrees_with_threshold():
    """predict_partial reflects score > threshold_ for normal and anomalous values."""
    model = _model(calibration_size=CALIBRATION_SIZE)
    for _ in range(12):
        model.fit_score_partial(np.array([1.0]))
    threshold = model.threshold_
    normal_score = model.score_partial(np.array([1.0]))
    anomaly_score = model.score_partial(np.array([10.0]))
    assert model.predict_partial(np.array([1.0])) == int(normal_score > threshold)
    assert model.predict_partial(np.array([10.0])) == int(anomaly_score > threshold)
    assert type(model.predict_partial(np.array([1.0]))) is int


def test_predict_partial_returns_int_zero_or_one():
    """predict_partial returns a plain Python int 0 or 1 for decision output."""
    model = _model(calibration_size=CALIBRATION_SIZE)
    for _ in range(12):
        model.fit_score_partial(np.array([1.0]))
    normal = model.predict_partial(np.array([1.0]))
    anomaly = model.predict_partial(np.array([10.0]))
    assert type(normal) is int and normal in (0, 1)
    assert type(anomaly) is int and anomaly in (0, 1)


def test_score_partial_does_not_mutate_state():
    """Scoring a value twice returns the same score and does not change what
    fitting it afterwards produces, compared with a twin that was not scored."""
    model_a = _model(calibration_size=CALIBRATION_SIZE)
    model_b = _model(calibration_size=CALIBRATION_SIZE)
    for _ in range(12):
        model_a.fit_score_partial(np.array([1.0]))
        model_b.fit_score_partial(np.array([1.0]))
    first = model_a.score_partial(np.array([10.0]))
    second = model_a.score_partial(np.array([10.0]))
    assert first == second
    assert model_a.fit_score_partial(np.array([10.0])) == model_b.fit_score_partial(
        np.array([10.0])
    )


def test_batch_fit_score_matches_partial_loop():
    """fit_score over a stream equals the sequential fit_score_partial loop."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 1))
    model_a = _model(calibration_size=10)
    batch_scores = model_a.fit_score(X)
    model_b = _model(calibration_size=10)
    partial_scores = [model_b.fit_score_partial(x) for x in X]
    np.testing.assert_array_equal(batch_scores, partial_scores)


def test_period_none_warms_up_after_two_windows():
    """Without periodic smoothing the warm-up ends after 2 * window_size."""
    model = FluxEV(window_size=3, period=None, calibration_size=10)
    scores = [model.fit_score_partial(np.array([1.0])) for _ in range(8)]
    assert scores[: 2 * 3] == [0.0] * (2 * 3)
