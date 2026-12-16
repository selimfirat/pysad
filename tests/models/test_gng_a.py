"""Dedicated tests for the GNGA decision-capable detector.

Covers constructor validation, the epsilon-based decision margin,
predict_partial parity with score_partial, fit_predict parity with
fit_score thresholding, bounded active prototypes, random_state
reproducibility, and score_partial immutability.
"""

import numpy as np
import pytest

from pysad.models import GNGA

NUM_FEATURES = 2
NUM_INSTANCES = 60


def _model(**kwargs):
    params = dict(max_neurons=10, random_state=3)
    params.update(kwargs)
    return GNGA(**params)


def _stream(seed=0):
    return np.random.RandomState(seed).normal(size=(NUM_INSTANCES, NUM_FEATURES))


def test_constructor_rejects_max_neurons_below_two():
    """max_neurons must be at least two."""
    for max_neurons in (0, 1, -1, -5):
        with pytest.raises(ValueError, match="max_neurons"):
            GNGA(max_neurons=max_neurons)
    GNGA(max_neurons=2)
    GNGA(max_neurons=10)


def test_constructor_rejects_k_below_one():
    """k must be at least one."""
    with pytest.raises(ValueError, match="k must be at least one"):
        GNGA(k=0)
    with pytest.raises(ValueError, match="k must be at least one"):
        GNGA(k=-3)


def test_predict_partial_parity_with_score_margin():
    """predict_partial equals int(score_partial > 0.0) and returns a Python int."""
    model = _model()
    X = _stream()
    for x in X[:20]:
        model.fit_partial(x)
    for x in X[20:40]:
        score = model.score_partial(x)
        assert model.predict_partial(x) == int(score > 0.0)
        assert type(model.predict_partial(x)) is int
        assert model.predict_partial(x) in (0, 1)


def test_predict_partial_returns_int_without_mutating_state():
    """Extra predict_partial calls do not change later scores."""
    model_a = _model(random_state=4)
    model_b = _model(random_state=4)
    X = _stream()
    for x in X[:30]:
        model_a.fit_partial(x)
        model_b.fit_partial(x)
    for x in X[30:35]:
        model_a.predict_partial(x)
    for x in X[35:45]:
        assert model_a.score_partial(x) == model_b.score_partial(x)


def test_fit_predict_parity_with_fit_score_threshold():
    """fit_predict equals fit_score thresholded at zero for the same stream."""
    model_a = _model(random_state=5)
    model_b = _model(random_state=5)
    X = _stream()
    decisions = model_a.fit_predict(X)
    scores = model_b.fit_score(X)
    assert decisions.dtype == np.int64
    assert decisions.shape == (len(X),)
    np.testing.assert_array_equal(decisions, (scores > 0.0).astype(np.int64))


def test_active_prototypes_stay_bounded():
    """The active graph never exceeds max_neurons."""
    model = _model(max_neurons=8, random_state=6)
    X = _stream(seed=1)
    for x in X:
        model.fit_partial(x)
    assert model.num_neurons_ <= model.max_neurons
