"""Behavior tests for the regime-stratified conformal calibrator.

These tests cover behavior the shared calibrator contracts do not: per-regime stratification,
regime eviction, and the default-regime equivalence with ConformalProbabilityCalibrator.
"""

import numpy as np
import pytest

from pysad.transform.probability_calibration import GroupConditionalConformalCalibrator


def test_max_regimes_evicts_the_least_recently_used_regime():
    calibrator = GroupConditionalConformalCalibrator(window_size=10, max_regimes=2)
    for score in np.full(10, 1.0):
        calibrator.fit_partial(float(score), regime="a")
    for score in np.full(10, 9.0):
        calibrator.fit_partial(float(score), regime="b")

    before_a = calibrator.transform_partial(5.0, regime="a")
    before_b = calibrator.transform_partial(5.0, regime="b")

    for score in np.full(10, 5.0):
        calibrator.fit_partial(float(score), regime="c")

    after_a = calibrator.transform_partial(5.0, regime="a")
    after_b = calibrator.transform_partial(5.0, regime="b")
    after_c = calibrator.transform_partial(6.0, regime="c")

    assert before_a == pytest.approx(1.0)
    assert before_b == pytest.approx(0.0)
    # Regime "a" was evicted, so its calibrated output resets to zero.
    assert after_a == pytest.approx(0.0)
    # Regime "b" is still tracked and unchanged.
    assert after_b == pytest.approx(0.0)
    # Regime "c" is active.
    assert after_c == pytest.approx(1.0)


def test_nan_scores_are_not_learned_and_transform_to_zero():
    calibrator = GroupConditionalConformalCalibrator(window_size=5)
    calibrator.fit_partial(float("nan"), regime="a")
    assert calibrator.transform_partial(1.0, regime="a") == 0.0
    assert calibrator.transform_partial(float("nan"), regime="a") == 0.0


def test_invalid_parameters_raise():
    with pytest.raises(ValueError, match="window_size must be at least 1."):
        GroupConditionalConformalCalibrator(window_size=0)
    with pytest.raises(ValueError, match="max_regimes must be at least 1."):
        GroupConditionalConformalCalibrator(max_regimes=0)
