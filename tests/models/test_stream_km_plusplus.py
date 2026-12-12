"""Public-behavior tests for StreamKMPlusPlus buffering, merge-and-reduce, and seeding."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from pysad.models import StreamKMPlusPlus


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_clusters": 0},
        {"coreset_size": 0},
        {"num_iterations": 0},
        {"n_max": 0},
    ],
)
def test_invalid_constructor_parameters(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        StreamKMPlusPlus(**kwargs)


def test_score_before_first_fit_is_zero() -> None:
    model = StreamKMPlusPlus(random_state=0)
    assert model.score_partial(np.array([1.0])) == 0.0


def test_non_finite_instance_is_not_fitted() -> None:
    model = StreamKMPlusPlus(random_state=0)
    model.fit_partial(np.array([1.0, 2.0]))
    normal_score = model.score_partial(np.array([1.0, 2.0]))
    model.fit_partial(np.array([np.inf, 2.0]))
    model.fit_partial(np.array([-np.inf, 2.0]))
    assert model.score_partial(np.array([1.0, 2.0])) == normal_score


def test_buffer_full_reduces_into_level_zero() -> None:
    model = StreamKMPlusPlus(coreset_size=2, random_state=0)
    for x in (np.array([0.0]), np.array([1.0]), np.array([2.0])):
        model.fit_partial(x)
    assert model.score_partial(np.array([1.0])) >= 0.0
    assert model.centers_.shape[0] == 2


def test_merge_and_reduce_folds_into_top_level() -> None:
    model = StreamKMPlusPlus(coreset_size=1, n_max=4, random_state=0)
    stream = np.arange(6.0, dtype=np.float64).reshape(-1, 1)
    for x in stream:
        model.fit_partial(x)
    assert model.score_partial(np.array([3.0])) >= 0.0


def test_identical_points_produce_finite_scores() -> None:
    model = StreamKMPlusPlus(coreset_size=2, random_state=0)
    for _ in range(10):
        model.fit_partial(np.array([1.0]))
    score = model.score_partial(np.array([1.0]))
    assert np.isfinite(score)
    assert score >= 0.0
    assert model.centers_.ndim == 2
    assert model.centers_.shape[1] == 1


def test_duplicate_points_produce_finite_scores_and_bounded_centers() -> None:
    model = StreamKMPlusPlus(coreset_size=2, num_clusters=3, random_state=0)
    stream = np.array([[0.0], [0.0], [1.0], [1.0], [2.0], [2.0]], dtype=np.float64)
    for x in stream:
        model.fit_partial(x)
    assert model.centers_.ndim == 2
    assert model.centers_.shape[1] == 1
    assert np.all(np.isfinite(model.centers_))
    for x in stream:
        score = model.score_partial(x)
        assert np.isfinite(score)
        assert score >= 0.0


def test_scores_are_deterministic_given_the_same_stream_and_seed() -> None:
    stream = np.arange(8.0, dtype=np.float64).reshape(-1, 1)
    first = StreamKMPlusPlus(coreset_size=2, random_state=5).fit_score(stream)
    second = StreamKMPlusPlus(coreset_size=2, random_state=5).fit_score(stream)
    np.testing.assert_array_equal(first, second)


def test_fewer_points_than_clusters_keeps_the_points_as_centers() -> None:
    model = StreamKMPlusPlus(coreset_size=200, num_clusters=5, random_state=0)
    points = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    for x in points:
        model.fit_partial(x)
    assert model.centers_.shape[0] == 3
    np.testing.assert_array_equal(model.centers_, points)


def test_farther_instance_scores_higher() -> None:
    model = StreamKMPlusPlus(coreset_size=2, random_state=0)
    for x in (np.array([0.0]), np.array([1.0]), np.array([2.0])):
        model.fit_partial(x)
    near_score = model.score_partial(np.array([1.0]))
    far_score = model.score_partial(np.array([100.0]))
    assert 0.0 <= near_score < far_score


def test_pickle_round_trip_keeps_scores_with_random_state() -> None:
    model = StreamKMPlusPlus(random_state=3)
    model.fit_partial(np.array([1.0]))
    restored = pickle.loads(pickle.dumps(model))
    assert restored.score_partial(np.array([1.0])) == model.score_partial(np.array([1.0]))


def test_pickle_without_random_state_recreates_rng() -> None:
    model = StreamKMPlusPlus(random_state=None)
    model.fit_partial(np.array([1.0]))
    restored = pickle.loads(pickle.dumps(model))
    assert restored.score_partial(np.array([1.0])) == model.score_partial(np.array([1.0]))


def test_use_rust_falls_back_to_numpy_when_kernel_missing() -> None:
    model = StreamKMPlusPlus(random_state=0, use_rust=True)
    for x in (np.array([0.0]), np.array([1.0]), np.array([2.0])):
        model.fit_partial(x)
    assert model.score_partial(np.array([1.0])) >= 0.0
