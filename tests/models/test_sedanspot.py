import numpy as np

import pysad.models


def _normal_stream(num_instances=60, seed=0):
    """Edges among five nodes, which are well connected and should score low."""
    rng = np.random.RandomState(seed)
    return rng.randint(0, 5, size=(num_instances, 2)).astype(np.float64)


def test_reservoir_stays_bounded_on_a_long_stream():
    model = pysad.models.SedanSpot(sample_size=10, random_state=3)
    X = _normal_stream(500, seed=1)
    scores = model.fit_score(X)
    assert scores.shape == (len(X),)
    assert np.all(np.isfinite(scores))
    assert len(model.reservoir_) == model.sample_size


def test_scoring_is_deterministic_given_the_same_stream():
    X = _normal_stream(60, seed=2)
    first = pysad.models.SedanSpot(random_state=1).fit_score(X)
    second = pysad.models.SedanSpot(random_state=1).fit_score(X)
    np.testing.assert_array_equal(first, second)


def test_bridge_and_burst_score_novel_edges_higher():
    normal = np.array(
        [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 0.0]],
        dtype=np.float64,
    )
    model = pysad.models.SedanSpot(sample_size=50, random_state=4)
    for x in normal:
        model.fit_partial(x)

    normal_score = model.score_partial(np.array([0.0, 1.0]))
    novel_score = model.score_partial(np.array([0.0, 100.0]))

    assert novel_score == 1.0
    assert 0.0 <= normal_score < 1.0
    assert novel_score > normal_score
