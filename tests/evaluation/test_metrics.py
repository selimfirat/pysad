import pytest


def helper_test_all_metrics(metric_classes, y_true, y_pred):
    import numpy as np

    for metric_cls, val in metric_classes.items():
        metric = metric_cls()

        for i, (yt, yp) in enumerate(zip(y_true, y_pred, strict=True)):
            metric.update(yt, yp)
            if i > 0:
                assert np.isclose(metric.get(), val)


def test_all_correct():
    import numpy as np

    from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric
    from pysad.utils import fix_seed

    fix_seed(61)

    metric_classes = [PrecisionMetric, RecallMetric, AUPRMetric, AUROCMetric]
    metric_classes = {metric_cls: 1.0 for metric_cls in metric_classes}
    y_true = np.random.randint(0, 2, size=(25,), dtype=np.int32)
    y_true[0] = 1
    y_true[1] = 0
    y_pred = y_true.copy()

    helper_test_all_metrics(metric_classes, y_true, y_pred)


def test_none_correct():
    import numpy as np

    from pysad.evaluation import AUROCMetric, PrecisionMetric, RecallMetric
    from pysad.utils import fix_seed

    fix_seed(61)

    metric_classes = {
        PrecisionMetric: 0.0,
        AUROCMetric: 0.0,
        RecallMetric: 0.0,
    }
    y_true = np.random.randint(0, 2, size=(25,), dtype=np.int32)
    y_true[0] = 1
    y_true[1] = 0
    y_pred = 1 - y_true.copy()

    helper_test_all_metrics(metric_classes, y_true, y_pred)


def test_base_sklearn_metric():
    """Test BaseSKLearnMetric functionality."""
    from sklearn.metrics import accuracy_score

    from pysad.evaluation import BaseSKLearnMetric

    class TestSKLearnMetric(BaseSKLearnMetric):
        def _evaluate(self, y_true, y_pred):
            return accuracy_score(y_true, y_pred)

    metric = TestSKLearnMetric()

    # Test with data
    metric.update(1, 1)  # Correct
    metric.update(0, 0)  # Correct
    metric.update(1, 0)  # Incorrect

    # Should have 2/3 accuracy
    accuracy = metric.get()
    assert abs(accuracy - 2.0 / 3.0) < 1e-10


def test_auroc_single_class_error():
    """Test AUROCMetric with single class throws expected error."""
    import pytest

    from pysad.evaluation import AUROCMetric

    metric = AUROCMetric()

    # Test with all same labels (should throw ValueError)
    metric.update(1, 0.5)
    metric.update(1, 0.7)
    metric.update(1, 0.3)

    # AUROC should throw ValueError with single class
    with pytest.raises(ValueError, match="Only one class present"):
        metric.get()


def test_precision_recall_threshold_on_model_scores():
    """Test PrecisionMetric and RecallMetric with a threshold on scores from a streaming model."""
    import numpy as np
    from sklearn.metrics import precision_score, recall_score

    from pysad.evaluation import PrecisionMetric, RecallMetric
    from pysad.models import StandardAbsoluteDeviation
    from pysad.utils import fix_seed

    fix_seed(61)

    X = np.random.normal(size=(200, 1))
    y_true = np.zeros(200, dtype=np.int32)
    y_true[50::25] = 1
    X[y_true == 1] += 6.0

    model = StandardAbsoluteDeviation()
    precision = PrecisionMetric(threshold=3.0)
    recall = RecallMetric(threshold=3.0)
    scores = []
    for x, yt in zip(X, y_true, strict=True):
        score = model.fit_score_partial(x)
        scores.append(score)
        precision.update(yt, score)
        recall.update(yt, score)

    y_pred = (np.asarray(scores) >= 3.0).astype(int)
    assert np.isclose(precision.get(), precision_score(y_true, y_pred))
    assert np.isclose(recall.get(), recall_score(y_true, y_pred))
    assert recall.get() > 0.0


def test_precision_recall_without_threshold_reject_scores():
    """Test PrecisionMetric and RecallMetric reject continuous scores immediately when threshold is None."""
    import pytest

    from pysad.evaluation import PrecisionMetric, RecallMetric

    for metric_cls in [PrecisionMetric, RecallMetric]:
        metric = metric_cls()
        metric.update(1, 1)
        with pytest.raises(ValueError, match="y_pred must be 0 or 1"):
            metric.update(1, 0.9)
        assert metric.get() == 1.0


def test_empty_metric_contract():
    """Test the empty metric contract for all evaluation metrics."""
    import pytest

    from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric

    # Precision and Recall return 0.0 before any samples
    assert PrecisionMetric().get() == 0.0
    assert PrecisionMetric(threshold=0.5).get() == 0.0
    assert RecallMetric().get() == 0.0
    assert RecallMetric(threshold=0.5).get() == 0.0

    # AUROC and AUPR raise ValueError before any samples
    with pytest.raises(ValueError, match="Only one class present in y_true"):
        AUROCMetric().get()

    with pytest.raises(ValueError, match="No samples recorded"):
        AUPRMetric().get()


def test_precision_recall_prefixes_match_sklearn():
    """Every prefix agrees, including undefined ratios and threshold ties."""
    import pytest
    from sklearn.metrics import precision_score, recall_score

    from pysad.evaluation import PrecisionMetric, RecallMetric

    labels = [0, 0, 1, 1, 0, 1, 0, 1]
    for threshold, predictions in [
        (None, [0, 1, 0, 1, 1, 1, 0, 0]),
        (0.5, [0.1, 0.5, 0.4, 0.8, 0.7, 0.5, 0.2, 0.3]),
        (-2.0, [-3.0, -2.0, -2.1, 0.0, 1.0, -2.0, -4.0, -3.0]),
    ]:
        classes = predictions if threshold is None else [int(p >= threshold) for p in predictions]
        for metric_cls, reference in [
            (PrecisionMetric, precision_score),
            (RecallMetric, recall_score),
        ]:
            metric = metric_cls(threshold=threshold)
            assert metric.get() == 0.0
            for end, (label, prediction) in enumerate(zip(labels, predictions, strict=True), 1):
                assert metric.update(label, prediction) is None
                expected = reference(labels[:end], classes[:end], zero_division=0)
                assert metric.get() == pytest.approx(expected)
                assert metric.get() == pytest.approx(expected)


def test_precision_recall_retained_state_is_bounded():
    """Serialization stays small after a long stream instead of retaining samples."""
    import pickle

    from pysad.evaluation import PrecisionMetric, RecallMetric

    for metric_cls in [PrecisionMetric, RecallMetric]:
        metric = metric_cls(threshold=0.5)
        for _ in range(250):
            for label, score in [(1, 0.8), (0, 0.7), (1, 0.2), (0, 0.1)]:
                metric.update(label, score)
        initial_size = len(pickle.dumps(metric))
        for _ in range(2500):
            for label, score in [(1, 0.8), (0, 0.7), (1, 0.2), (0, 0.1)]:
                metric.update(label, score)
        # Allow integer counters to grow, but no storage proportional to the stream.
        assert len(pickle.dumps(metric)) <= initial_size + 64
        assert metric.get() == 0.5


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_matthews_correlation_stream(threshold):
    from pysad.evaluation import MatthewsCorrelationMetric

    metric = MatthewsCorrelationMetric(threshold=threshold)
    labels = [1, 0, 0, 1, 1, 0, 0]
    predictions = [1, 0, 1, 0, 1, 0, 0]
    scores = [0.9, 0.1, 0.5, 0.4, 0.8, 0.2, 0.3]
    expected = [0.0, 1.0, 0.5, 0.0, 1 / 6, 1 / 3, 5 / 12]
    assert metric.get() == 0.0
    for label, prediction, score, value in zip(labels, predictions, scores, expected, strict=True):
        metric.update(label, prediction if threshold is None else score)
        assert metric.get() == pytest.approx(value)
        assert metric.get() == pytest.approx(value)


@pytest.mark.parametrize(
    "labels,predictions,expected",
    [
        ([0, 1], [1, 0], -1.0),
        ([0, 1, 0, 1], [0, 0, 1, 1], 0.0),
        ([0, 0], [0, 1], 0.0),
        ([1, 1], [0, 1], 0.0),
        ([0, 1], [0, 0], 0.0),
        ([0, 1], [1, 1], 0.0),
        ([0] * 99 + [1], [0] * 100, 0.0),
    ],
)
def test_matthews_correlation_edge_cases(labels, predictions, expected):
    from pysad.evaluation import MatthewsCorrelationMetric

    metric = MatthewsCorrelationMetric()
    for label, prediction in zip(labels, predictions, strict=True):
        metric.update(label, prediction)
    assert metric.get() == pytest.approx(expected)


@pytest.mark.parametrize(
    "threshold,label,prediction", [(None, 2, 1), (None, 1, 0.9), (0.5, -1, 0.8)]
)
def test_matthews_correlation_rejects_nonbinary_inputs(threshold, label, prediction):
    from pysad.evaluation import MatthewsCorrelationMetric

    metric = MatthewsCorrelationMetric(threshold=threshold)
    metric.update(1, 1)
    metric.update(0, 0)
    with pytest.raises(ValueError):
        metric.update(label, prediction)
    assert metric.get() == 1.0


@pytest.mark.parametrize(
    "metric_name",
    [
        "PrecisionMetric",
        "RecallMetric",
        "F1Metric",
        "BalancedAccuracyMetric",
        "MatthewsCorrelationMetric",
    ],
)
def test_invalid_batch_preserves_confusion_metric_score(metric_name):
    import pysad.evaluation as evaluation

    cls = getattr(evaluation, metric_name)
    m = cls()
    m.update(1, 1)
    m.update(0, 0)
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        m.update_batch([1, 2], [1, 0])
    with pytest.raises(ValueError, match="y_pred must be 0 or 1"):
        m.update_batch([1, 0], [1, 0.3])
    with pytest.raises(ValueError, match="same length"):
        m.update_batch([1, 0], [1])
    assert m.get() == 1.0


def test_log_loss_metric_sequential_and_batch():
    """Verify LogLossMetric against independent expected values for sequential and batch updates."""
    import numpy as np

    from pysad.evaluation import LogLossMetric, RollingMetric

    metric = LogLossMetric()
    assert metric.get() is None

    y_true = [1, 0, 1, 0]
    y_pred = [0.8, 0.2, 0.6, 0.1]

    expected_losses = [
        -np.log(0.8),
        -np.log(1.0 - 0.2),
        -np.log(0.6),
        -np.log(1.0 - 0.1),
    ]
    expected_means = np.cumsum(expected_losses) / np.arange(1, len(expected_losses) + 1)

    for i, (yt, yp) in enumerate(zip(y_true, y_pred, strict=True)):
        metric.update(yt, yp)
        assert np.isclose(metric.get(), expected_means[i])

    # Batch update
    batch_metric = LogLossMetric()
    batch_metric.update_batch(y_true, y_pred)
    assert np.isclose(batch_metric.get(), expected_means[-1])
    assert np.isclose(batch_metric.get(), metric.get())

    # Rolling metric compatibility
    rolling = RollingMetric(LogLossMetric, window_size=2)
    rolling.update_batch(y_true, y_pred)
    # Most recent 2 pairs are (1, 0.6) and (0, 0.1)
    rolling_expected = (-np.log(0.6) - np.log(0.9)) / 2.0
    assert np.isclose(rolling.get(), rolling_expected)


def test_log_loss_metric_boundary_probabilities():
    """Verify LogLossMetric clipping at boundary probabilities 0.0 and 1.0."""
    import numpy as np

    from pysad.evaluation import LogLossMetric

    eps = 1e-12
    metric = LogLossMetric(eps=eps)

    # Perfect predictions: loss should be close to 0
    metric.update(1, 1.0)
    assert np.isclose(metric.get(), -np.log(1.0 - eps), atol=1e-10)

    metric_zero = LogLossMetric(eps=eps)
    metric_zero.update(0, 0.0)
    assert np.isclose(metric_zero.get(), -np.log(1.0 - eps), atol=1e-10)

    # Completely wrong predictions: loss is bounded by -log(eps)
    metric_wrong = LogLossMetric(eps=eps)
    metric_wrong.update(1, 0.0)
    assert np.isclose(metric_wrong.get(), -np.log(eps))


def test_log_loss_metric_invalid_inputs():
    """Verify LogLossMetric input validation."""
    import pytest

    from pysad.evaluation import LogLossMetric

    with pytest.raises(ValueError, match="eps must be strictly between 0 and 0.5"):
        LogLossMetric(eps=0.0)
    with pytest.raises(ValueError, match="eps must be strictly between 0 and 0.5"):
        LogLossMetric(eps=-0.1)
    with pytest.raises(ValueError, match="eps must be strictly between 0 and 0.5"):
        LogLossMetric(eps=0.5)
    with pytest.raises(ValueError, match="eps must be strictly between 0 and 0.5"):
        LogLossMetric(eps=float("nan"))
    with pytest.raises(ValueError, match="eps must be strictly between 0 and 0.5"):
        LogLossMetric(eps=1e-20)

    m = LogLossMetric()
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        m.update(2, 0.5)
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        m.update(-1, 0.5)

    with pytest.raises(ValueError, match="y_pred must be a probability between 0 and 1"):
        m.update(1, 1.5)
    with pytest.raises(ValueError, match="y_pred must be a probability between 0 and 1"):
        m.update(1, -0.1)
    with pytest.raises(ValueError, match="y_pred must be a probability between 0 and 1"):
        m.update(1, float("nan"))


@pytest.mark.parametrize("eps", [1e-15, 1e-12, 1e-6, 0.01, 0.49])
def test_log_loss_metric_finite_boundary_loss(eps):
    """Verify that every accepted eps produces strictly finite loss on boundary instances."""
    import numpy as np

    from pysad.evaluation import LogLossMetric

    metric = LogLossMetric(eps=eps)
    for yt in (0, 1):
        for yp in (0.0, 1.0):
            metric.update(yt, yp)
            assert np.isfinite(metric.get())
            assert metric.get() > 0.0


@pytest.mark.parametrize(
    "metric_cls",
    [
        "AUROCMetric",
        "AUPRMetric",
        "PrecisionMetric",
        "RecallMetric",
        "F1Metric",
        "BalancedAccuracyMetric",
        "MatthewsCorrelationMetric",
    ],
)
def test_metrics_empty_batch(metric_cls):
    """Empty batches preserve the score and allow later updates."""

    import numpy as np

    import pysad.evaluation as pe

    cls = getattr(pe, metric_cls)
    metric = cls()

    metric.update(1, 1)
    metric.update(0, 0)
    metric.update(1, 0)

    val_before = metric.get()

    metric.update_batch([], [])
    assert metric.get() == val_before

    metric.update_batch(np.array([], dtype=int), np.array([], dtype=float))
    assert metric.get() == val_before

    metric.update(0, 1)
    reference = cls()
    reference.update_batch([1, 0, 1, 0], [1, 0, 0, 1])
    assert metric.get() == reference.get()


PROBABILITY_METRICS = [
    "BrierScoreMetric",
    "ExpectedCalibrationErrorMetric",
    "LogLossMetric",
]


@pytest.mark.parametrize("metric_name", PROBABILITY_METRICS)
@pytest.mark.parametrize("as_array", [False, True])
def test_probability_metric_batch_matches_sequential(metric_name, as_array):
    """Vectorized batches give the same state as sequential updates, including bin edges."""
    import numpy as np

    import pysad.evaluation as evaluation

    cls = getattr(evaluation, metric_name)
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=200)
    probabilities = rng.random(200)
    probabilities[:12] = [0.0, 1.0, 0.1, 0.2, 0.5, 0.9, 0.3, 0.7, 0.0, 1.0, 0.6, 0.4]
    if not as_array:
        labels, probabilities = labels.tolist(), probabilities.tolist()

    sequential = cls()
    for label, probability in zip(labels, probabilities, strict=True):
        sequential.update(label, probability)

    batched = cls()
    batched.update(1, 0.25)
    batched.update(0, 0.75)
    reference = cls()
    reference.update(1, 0.25)
    reference.update(0, 0.75)
    for label, probability in zip(labels, probabilities, strict=True):
        reference.update(label, probability)

    assert batched.update_batch(labels, probabilities) is batched
    assert batched.get() == pytest.approx(reference.get())
    assert batched.has_both_classes() == reference.has_both_classes()

    fresh = cls().update_batch(labels, probabilities)
    assert fresh.get() == pytest.approx(sequential.get())
    if metric_name == "ExpectedCalibrationErrorMetric":
        np.testing.assert_array_equal(fresh.counts_, sequential.counts_)


@pytest.mark.parametrize("metric_name", PROBABILITY_METRICS)
@pytest.mark.parametrize(
    "labels, probabilities, match",
    [
        ([1, 2], [0.5, 0.5], "y_true must be 0 or 1"),
        ([1, -1], [0.5, 0.5], "y_true must be 0 or 1"),
        ([1, 0], [0.5, 1.5], "y_pred must be a"),
        ([1, 0], [0.5, -0.1], "y_pred must be a"),
        ([1, 0], [0.5, float("nan")], "y_pred must be a"),
        ([1, 0], [0.5, float("inf")], "y_pred must be a"),
        ([1, 0], [0.5], "same length"),
    ],
)
def test_probability_metric_invalid_batch_leaves_state_unchanged(
    metric_name, labels, probabilities, match
):
    """A batch with any invalid pair raises before updating the metric."""
    import pysad.evaluation as evaluation

    cls = getattr(evaluation, metric_name)
    metric = cls()
    metric.update(1, 0.8)
    before = metric.get()

    with pytest.raises(ValueError, match=match):
        metric.update_batch(labels, probabilities)

    assert metric.get() == before
    assert not metric.has_both_classes()
    metric.update(0, 0.2)
    reference = cls()
    reference.update(1, 0.8)
    reference.update(0, 0.2)
    assert metric.get() == reference.get()


@pytest.mark.parametrize("metric_name", PROBABILITY_METRICS)
def test_probability_metric_empty_batch(metric_name):
    """Empty batches keep the empty or current score and allow later updates."""
    import numpy as np

    import pysad.evaluation as evaluation

    cls = getattr(evaluation, metric_name)
    metric = cls()
    empty = metric.get()
    assert metric.update_batch([], []) is metric
    assert metric.update_batch(np.array([], dtype=int), np.array([], dtype=float)) is metric
    assert metric.get() == empty

    metric.update(1, 0.8)
    before = metric.get()
    metric.update_batch([], [])
    assert metric.get() == before

def test_auroc_rejects_invalid_single_label():
    import pytest

    from pysad.evaluation import AUROCMetric

    metric = AUROCMetric()
    metric.update(0, 0.1)
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        metric.update(2, 0.9)
    assert metric.y_true == [0]
    assert metric.y_pred == [0.1]


def test_aupr_rejects_invalid_single_label():
    import pytest

    from pysad.evaluation import AUPRMetric

    metric = AUPRMetric()
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        metric.update(-1, 0.5)
    assert metric.y_true == []


def test_auroc_rejects_invalid_batch_without_mutating_state():
    import pytest

    from pysad.evaluation import AUROCMetric

    metric = AUROCMetric()
    metric.update(1, 0.7)
    with pytest.raises(ValueError, match="y_true must be 0 or 1"):
        metric.update_batch([0, 1, 3], [0.2, 0.4, 0.6])
    assert metric.y_true == [1]
    assert metric.y_pred == [0.7]


def test_aupr_accepts_valid_batch():
    import numpy as np

    from pysad.evaluation import AUPRMetric

    metric = AUPRMetric()
    metric.update_batch([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert metric.y_true == [0, 1, 0, 1]
    assert np.isfinite(metric.get())
