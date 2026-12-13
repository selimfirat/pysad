"""Dedicated tests for the RelativeEntropy decision-output detector.

Covers the sliding and non-overlapping step modes, the c_th rarity threshold,
the degenerate constant range, decision output, score_partial immutability, and
input validation not exercised by the shared contract suites.
"""

import numpy as np
import pytest

from pysad.models import RelativeEntropy

WINDOW_SIZE = 5
MIN_VAL = 0.0
MAX_VAL = 1.0


def _model(**kwargs):
    params = dict(min_val=MIN_VAL, max_val=MAX_VAL, window_size=WINDOW_SIZE)
    params.update(kwargs)
    return RelativeEntropy(**params)


def test_default_step_produces_decision_scores():
    """With the default step=1 every closing window scores 0.0 or 1.0."""
    model = _model()
    scores = [model.fit_score_partial(x) for x in np.full(10, 0.5)]
    assert all(type(score) is float for score in scores)
    assert all(score in (0.0, 1.0) for score in scores)


def test_window_agreeing_with_no_hypothesis_scores_one():
    """A window that agrees with no learned hypothesis scores 1.0, and scoring
    it does not learn it."""
    model = _model()
    for x in np.full(5, 0.5):
        model.fit_score_partial(x)
    assert model.score_partial(np.array([0.9])) == 1.0
    # score_partial did not learn: the same disagreeing value still scores 1.0.
    assert model.score_partial(np.array([0.9])) == 1.0


def test_non_overlapping_step_scores_only_closing_values():
    """With step=window_size only the value that closes a window can score
    nonzero; all other values score 0.0."""
    model = _model(step=WINDOW_SIZE)
    stream = np.concatenate([np.full(5, 0.5), np.full(5, 0.0)])
    scores = [model.fit_score_partial(x) for x in stream]
    assert all(score in (0.0, 1.0) for score in scores)
    # Positions 1-4 and 6-9 do not close a window; position 10 closes and disagrees.
    assert scores == [0.0] * 9 + [1.0]


def test_c_th_one_never_flags_agreeing_windows():
    """At the default c_th=1 a window agreeing with a hypothesis always scores 0.0."""
    model = _model(c_th=1)
    scores = [model.fit_score_partial(x) for x in np.full(8, 0.5)]
    assert scores == [0.0] * 8


def test_c_th_greater_than_one_flags_until_count_exceeds_threshold():
    """With c_th=2 the first recurring window agrees and scores 1.0, then stops."""
    model = _model(c_th=2)
    scores = [model.fit_score_partial(x) for x in np.full(8, 0.5)]
    assert scores == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_constant_range_always_scores_zero():
    """When min_val equals max_val the buckets have no width and every score is 0.0."""
    model = RelativeEntropy(min_val=0.5, max_val=0.5, window_size=WINDOW_SIZE)
    scores = [model.fit_score_partial(x) for x in np.full(10, 0.5)]
    assert scores == [0.0] * 10


def test_predict_partial_returns_int_zero_or_one():
    """predict_partial returns a plain Python int 0 or 1 for decision output."""
    model = _model()
    for x in np.full(5, 0.5):
        model.fit_score_partial(x)
    normal = model.predict_partial(np.array([0.5]))
    anomaly = model.predict_partial(np.array([0.9]))
    assert type(normal) is int and normal in (0, 1)
    assert type(anomaly) is int and anomaly in (0, 1)


def test_score_partial_does_not_mutate_state():
    """Scoring the same disagreeing value twice returns the same score and leaves
    the model unlearned, so fitting it afterwards still scores it as new."""
    model = _model()
    for x in np.full(5, 0.5):
        model.fit_score_partial(x)
    first = model.score_partial(np.array([0.9]))
    second = model.score_partial(np.array([0.9]))
    assert first == second == 1.0
    # If scoring had learned, this window would agree with the new hypothesis
    # and score 0.0 at c_th=1. It scores 1.0, so no hypothesis was added.
    assert model.fit_score_partial(np.array([0.9])) == 1.0


def test_multivariate_input_raises_value_error():
    """fit_partial and score_partial reject instances with more than one value."""
    model = _model()
    with pytest.raises(ValueError, match="RelativeEntropy"):
        model.fit_partial(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="RelativeEntropy"):
        model.score_partial(np.array([1.0, 2.0]))


def test_nan_input_raises_value_error():
    """fit_partial and score_partial reject NaN instances."""
    model = _model()
    with pytest.raises(ValueError, match="RelativeEntropy"):
        model.fit_partial(np.array([np.nan]))
    with pytest.raises(ValueError, match="RelativeEntropy"):
        model.score_partial(np.array([np.nan]))
