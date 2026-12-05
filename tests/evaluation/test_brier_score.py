import pytest


@pytest.mark.parametrize(
    "y_true, y_pred",
    [
        ([0, 0, 1, 1, 0, 1], [0.1, 0.4, 0.8, 0.3, 0.9, 0.6]),
        ([0, 0, 0], [0.0, 0.5, 1.0]),
        ([1, 1, 1], [0.0, 0.5, 1.0]),
        ([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]),
        ([0, 1, 0, 1], [1.0, 0.0, 1.0, 0.0]),
    ],
)
def test_brier_score_matches_sklearn_at_each_prefix(y_true, y_pred):
    from sklearn.metrics import brier_score_loss

    from pysad.evaluation import BrierScoreMetric

    metric = BrierScoreMetric()
    for end, (label, probability) in enumerate(zip(y_true, y_pred, strict=True), start=1):
        metric.update(label, probability)
        expected = brier_score_loss(y_true[:end], y_pred[:end], pos_label=1)
        assert metric.get() == pytest.approx(expected)
        assert isinstance(metric.get(), float)
