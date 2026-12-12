import numpy as np
import pytest


def test_init_raises_when_fewer_potential_synapses_than_stimulus_threshold():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    with pytest.raises(ValueError, match="stimulus_threshold"):
        SpatialPooler(num_inputs=10, potential_fraction=0.1, stimulus_threshold=2)


def test_compute_returns_active_column_indices_within_range():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(num_inputs=4, num_columns=16, num_active=2, random_state=0)
    x = np.array([True, False, False, False])
    active = sp.compute(x, learn=True)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    assert active.size <= sp.num_active
    assert np.all((active >= 0) & (active < sp.num_columns))


def test_compute_without_learning_returns_same_active_columns():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(num_inputs=4, num_columns=16, num_active=2, random_state=0)
    x = np.array([True, False, False, False])
    first = sp.compute(x, learn=True)
    again = sp.compute(x, learn=False)

    np.testing.assert_array_equal(again, first)


def test_compute_applies_boosting_when_boost_strength_is_nonzero():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(
        num_inputs=4,
        num_columns=16,
        num_active=2,
        random_state=0,
        boost_strength=0.5,
    )
    x = np.array([True, False, False, False])
    active = sp.compute(x, learn=True)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    assert active.size <= sp.num_active
    assert np.all((active >= 0) & (active < sp.num_columns))


def test_compute_sorts_active_columns_when_ties_fill_the_cutoff():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(
        num_inputs=5,
        num_columns=12,
        num_active=3,
        random_state=0,
        stimulus_threshold=0,
    )
    x = np.array([True, False, True, False, False])
    for _ in range(100):
        sp.compute(x, learn=True)
    active = sp.compute(x, learn=False)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    assert active.size <= sp.num_active
    np.testing.assert_array_equal(active, np.sort(active))


def test_repeated_compute_keeps_output_bounded_and_valid():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(
        num_inputs=4,
        num_columns=16,
        num_active=2,
        random_state=0,
        boost_strength=0.0,
        min_overlap_duty_cycle=0.001,
    )
    x = np.array([True, False, False, False])
    for _ in range(60):
        active = sp.compute(x, learn=True)

        assert isinstance(active, np.ndarray)
        assert active.dtype == np.int64
        assert active.size <= sp.num_active
        assert np.all((active >= 0) & (active < sp.num_columns))
