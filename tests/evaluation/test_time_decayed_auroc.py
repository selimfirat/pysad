import numpy as np
import pytest


@pytest.mark.parametrize("decay_factor", [0.5, 0.9, 1.0])
def test_matches_weighted_auroc_after_each_update(decay_factor):
    from sklearn.metrics import roc_auc_score

    from pysad.evaluation import TimeDecayedAUROCMetric

    labels = [0, 1, 0, 1, 1, 0]
    scores = [-2.0, 1.0, 1.0, -1.0, 3.0, 2.0]
    metric = TimeDecayedAUROCMetric(decay_factor=decay_factor)
    for count, (label, score) in enumerate(zip(labels, scores, strict=True), start=1):
        metric.update(label, score)
        assert metric.has_both_classes() == (count > 1)
        if count > 1:
            weights = decay_factor ** np.arange(count - 1, -1, -1)
            expected = roc_auc_score(labels[:count], scores[:count], sample_weight=weights)
            assert metric.get() == pytest.approx(expected)
            assert metric.get() == pytest.approx(expected)
            assert isinstance(metric.get(), float)


def test_recent_pairs_change_ranking():
    from pysad.evaluation import TimeDecayedAUROCMetric

    metric = TimeDecayedAUROCMetric(decay_factor=0.5)
    metric.update_batch([0, 1, 0, 1], [0.0, 1.0, 1.0, 0.0])
    # Class weights are (1/8, 1/2) and (1/4, 1). Ties count as half a win.
    assert metric.get() == pytest.approx(0.2)


@pytest.mark.parametrize("scores, expected", [([0, 1], 1.0), ([1, 0], 0.0), ([1, 1], 0.5)])
def test_score_order_and_ties(scores, expected):
    from pysad.evaluation import TimeDecayedAUROCMetric

    metric = TimeDecayedAUROCMetric()
    metric.update_batch([0, 1], scores)
    assert metric.get() == pytest.approx(expected)


def test_batch_preserves_stream_order():
    from pysad.evaluation import TimeDecayedAUROCMetric

    labels = [0, 1, 0, 1]
    scores = [0.0, 1.0, 1.0, 0.0]
    metric = TimeDecayedAUROCMetric(decay_factor=0.5)
    assert metric.update_batch(iter(labels[:2]), iter(scores[:2])) is metric
    metric.update_batch(np.array(labels[2:]), np.array(scores[2:]))
    assert metric.get() == pytest.approx(0.2)


@pytest.mark.parametrize("labels", [[], [0], [1, 1]])
def test_requires_both_classes(labels):
    from pysad.evaluation import TimeDecayedAUROCMetric

    metric = TimeDecayedAUROCMetric()
    metric.update_batch(labels, labels)
    assert not metric.has_both_classes()
    with pytest.raises(ValueError):
        metric.get()


@pytest.mark.parametrize("decay_factor", [0.0, -0.1, 1.1, np.nan, np.inf])
def test_rejects_invalid_decay(decay_factor):
    from pysad.evaluation import TimeDecayedAUROCMetric

    with pytest.raises(ValueError, match="decay_factor"):
        TimeDecayedAUROCMetric(decay_factor=decay_factor)


def test_long_gap_between_classes_keeps_auc_defined():
    from pysad.evaluation import TimeDecayedAUROCMetric

    metric = TimeDecayedAUROCMetric(decay_factor=0.5)
    metric.update(1, 2.0)
    metric.update_batch([0] * 2000, [0.0] * 2000)
    assert metric.get() == pytest.approx(1.0)
