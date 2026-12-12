"""Targeted tests for ABSAD: single scoring in fit_score_partial and both SNN branches.

These tests exercise behaviour not covered by the shared suites: the short-stream
parameters use ``num_references == num_neighbors``, so the ``num_references <
num_neighbors`` branch of ``_select_reference_set`` is only tested here.
"""

import numpy as np
import pytest

from pysad.models import ABSAD
from pysad.utils import fix_seed

WINDOW_SIZE = 60
NUM_NEIGHBORS = 20


def _stream(seed, num_instances=400, num_features=6):
    fix_seed(seed)
    return np.random.RandomState(seed).randn(num_instances, num_features)


@pytest.mark.parametrize("num_references", [NUM_NEIGHBORS, 8])
def test_fit_score_partial_matches_score_then_fit(num_references):
    """fit_score_partial scores equal score_partial followed by fit_partial within 1e-12.

    Covers both ``num_references == num_neighbors`` and ``num_references < num_neighbors``.
    """
    X = _stream(0)
    combined = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=num_references
    )
    separate = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=num_references
    )

    combined_scores = [combined.fit_score_partial(x) for x in X]
    separate_scores = []
    for x in X:
        separate_scores.append(separate.score_partial(x))
        separate.fit_partial(x)

    assert all(type(score) is float for score in combined_scores)
    assert all(type(score) is float for score in separate_scores)
    np.testing.assert_allclose(combined_scores, separate_scores, atol=1e-12, rtol=0.0)


def test_score_partial_does_not_mutate_state():
    """Scoring the same instance twice returns the same score and leaves the window unchanged."""
    X = _stream(1)
    model = ABSAD(window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=8)
    for x in X[:30]:
        model.fit_score_partial(x)

    x = X[30]
    first = model.score_partial(x)
    second = model.score_partial(x)

    assert type(first) is float and type(second) is float
    assert first == second
    assert np.isfinite(first)


def test_fit_score_partial_rejects_nan():
    """fit_score_partial raises a ValueError naming the model on a NaN instance."""
    model = ABSAD(window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=8)
    instance = np.full(3, np.nan)
    with pytest.raises(ValueError, match="ABSAD does not accept NaN values"):
        model.fit_score_partial(instance)


@pytest.mark.parametrize("num_references", [NUM_NEIGHBORS, 8])
def test_snn_reference_branches_produce_finite_deterministic_scores(num_references):
    """Both SNN branches run on a full stream and give finite, deterministic scores."""
    X = _stream(2)
    first = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=num_references
    ).fit_score(X)
    second = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=num_references
    ).fit_score(X)

    assert first.shape == (len(X),)
    assert second.shape == (len(X),)
    assert np.all(np.isfinite(first))
    assert np.all(np.isfinite(second))
    np.testing.assert_array_equal(first, second)


def test_snn_filtering_changes_scores_when_references_less_than_neighbors():
    """When num_references < num_neighbors the scores differ from the all-candidates case."""
    X = _stream(3)
    all_candidates = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=NUM_NEIGHBORS
    ).fit_score(X)
    snn_filtered = ABSAD(
        window_size=WINDOW_SIZE, num_neighbors=NUM_NEIGHBORS, num_references=8
    ).fit_score(X)

    assert np.all(np.isfinite(all_candidates)) and np.all(np.isfinite(snn_filtered))
    assert not np.allclose(all_candidates, snn_filtered, atol=1e-12, rtol=0.0)


def test_constructor_rejects_num_neighbors_above_window_size():
    """num_neighbors must not exceed window_size."""
    with pytest.raises(ValueError, match="num_neighbors"):
        ABSAD(window_size=10, num_neighbors=20)


def test_constructor_rejects_non_positive_window_size():
    """window_size must be positive."""
    with pytest.raises(ValueError, match="window_size"):
        ABSAD(window_size=0)


def test_constructor_rejects_num_references_above_num_neighbors():
    """num_references must not exceed num_neighbors."""
    with pytest.raises(ValueError, match="num_references"):
        ABSAD(window_size=20, num_neighbors=10, num_references=15)


def test_constructor_rejects_negative_theta():
    """theta must be non-negative."""
    with pytest.raises(ValueError, match="theta"):
        ABSAD(theta=-0.1)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_constructor_rejects_confidence_out_of_range(confidence):
    """confidence must lie strictly between 0 and 1."""
    with pytest.raises(ValueError, match="confidence"):
        ABSAD(confidence=confidence)


def test_control_limit_degenerate_std_returns_max_score():
    """A constant window has zero LOS std, so the control limit is the max score."""
    model = ABSAD(window_size=10, num_neighbors=5, num_references=5)
    for _ in range(10):
        model.fit_score_partial(np.ones(3))

    assert model.control_limit_ == 0.0


def test_control_limit_single_score_returns_that_score():
    """A one-point window returns its only score as the control limit."""
    model = ABSAD(window_size=1, num_neighbors=1, num_references=1)
    model.fit_score_partial(np.ones(3))

    assert model.control_limit_ == 0.0


def test_control_limit_tiny_confidence_falls_back_to_quantile():
    """A confidence below the lowest KDE mass falls back to the quantile limit."""
    model = ABSAD(window_size=10, num_neighbors=5, num_references=5, confidence=1e-10)
    rng = np.random.RandomState(0)
    model.fit_score(rng.randn(12, 3))

    assert model.control_limit_ is not None
    assert np.isfinite(model.control_limit_)
