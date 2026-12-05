import math

import pytest


def _single_instance_scores():
    import pysad.evaluation as evaluation

    return [
        ("PrecisionMetric", evaluation.PrecisionMetric(threshold=0.5), 1.0),
        ("RecallMetric", evaluation.RecallMetric(threshold=0.5), 1.0),
        ("F1Metric", evaluation.F1Metric(threshold=0.5), 1.0),
        ("BalancedAccuracyMetric", evaluation.BalancedAccuracyMetric(threshold=0.5), 1.0),
        ("MatthewsCorrelationMetric", evaluation.MatthewsCorrelationMetric(threshold=0.5), 0.0),
        ("BrierScoreMetric", evaluation.BrierScoreMetric(), 0.04),
        ("ExpectedCalibrationErrorMetric", evaluation.ExpectedCalibrationErrorMetric(), 0.2),
        ("LogLossMetric", evaluation.LogLossMetric(), -math.log(0.8)),
        ("AUPRMetric", evaluation.AUPRMetric(), 1.0),
    ]


@pytest.mark.parametrize(("name", "metric", "expected"), _single_instance_scores())
def test_single_instance_get_returns_value(name, metric, expected):
    """One valid update produces a score instead of raising or staying empty."""
    metric.update(1, 0.8)
    assert metric.get() == pytest.approx(expected)
    assert isinstance(metric.get(), float)


def test_threshold_boundary_and_nan_single_instance():
    """A score exactly at the threshold counts as positive; NaN counts as negative without error."""
    import pysad.evaluation as evaluation

    metric = evaluation.PrecisionMetric(threshold=0.5)
    metric.update(1, 0.5)
    assert metric.get() == pytest.approx(1.0)

    metric.update(0, 0.5)
    assert metric.get() == pytest.approx(0.5)

    metric.update(1, float("nan"))
    # NaN is below the threshold, so it counts as a negative prediction.
    tp, fp = 1, 1
    assert metric.get() == pytest.approx(tp / (tp + fp))

    metric.update(1, float("-inf"))
    assert metric.get() == pytest.approx(0.5)

    # Without a threshold, NaN and non-binary scores are rejected immediately.
    plain = evaluation.PrecisionMetric()
    with pytest.raises(ValueError, match="y_pred must be 0 or 1"):
        plain.update(1, float("nan"))
