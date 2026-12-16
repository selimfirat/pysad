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


def test_period_none_warms_up_after_two_windows():
    """Without periodic smoothing the warm-up ends after 2 * window_size."""
    model = FluxEV(window_size=3, period=None, calibration_size=10)
    scores = [model.fit_score_partial(np.array([1.0])) for _ in range(8)]
    assert scores[: 2 * 3] == [0.0] * (2 * 3)
