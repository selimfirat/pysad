import numpy as np
import pytest


@pytest.mark.parametrize(
    "num_bins, labels, probabilities, expected",
    [
        (
            2,
            [1, 0, 1, 0, 1, 0],
            [0.25, 0.25, 0.75, 0.75, 0.5, 1.0],
            [0.75, 0.25, 0.25, 0.25, 0.1, 0.25],
        ),
        (1, [1, 0, 1, 0], [0.25, 0.75, 1.0, 0.0], [0.75, 0.0, 0.0, 0.0]),
        (4, [0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
        (4, [1, 0, 1, 0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_ece_hand_calculated_prefixes(num_bins, labels, probabilities, expected):
    from pysad.evaluation import ExpectedCalibrationErrorMetric

    metric = ExpectedCalibrationErrorMetric(num_bins=num_bins)
    for label, probability, score in zip(labels, probabilities, expected, strict=True):
        metric.update(label, probability)
        assert metric.get() == pytest.approx(score)
        assert isinstance(metric.get(), float)


@pytest.mark.parametrize(
    "edge, side, expected",
    [
        (0.1, -np.inf, 0.5),
        (0.3, -np.inf, 0.5),
        (0.7, -np.inf, 0.5),
        (0.9, -np.inf, 0.5),
        (0.1, np.inf, 0.4),
        (0.3, np.inf, 0.2),
        (0.7, np.inf, 0.2),
        (0.9, np.inf, 0.4),
    ],
)
def test_ece_internal_edges_start_the_next_bin(edge, side, expected):
    from pysad.evaluation import ExpectedCalibrationErrorMetric

    metric = ExpectedCalibrationErrorMetric()
    metric.update(1, edge)
    metric.update(0, np.nextafter(edge, side))
    assert metric.get() == pytest.approx(expected)


@pytest.mark.parametrize("num_bins", [0, -1, 1.5])
def test_ece_rejects_invalid_bin_counts(num_bins):
    from pysad.evaluation import ExpectedCalibrationErrorMetric

    with pytest.raises((ValueError, TypeError)):
        ExpectedCalibrationErrorMetric(num_bins=num_bins)
