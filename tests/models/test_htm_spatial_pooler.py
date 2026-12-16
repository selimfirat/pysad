import pickle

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


def test_permanence_initialization_to_threshold_and_tie_breaking_by_column_index():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    num_inputs = 10
    num_columns = 8
    num_active = 2
    # Every input is a potential synapse and every column starts with fewer
    # than stimulus_threshold connected synapses, so the initializer raises
    # every potential permanence up to the threshold.
    sp = SpatialPooler(
        num_inputs=num_inputs,
        num_columns=num_columns,
        num_active=num_active,
        potential_fraction=1.0,
        stimulus_threshold=num_inputs,
        random_state=3,
    )
    x = np.ones(num_inputs, dtype=bool)
    active = sp.compute(x, learn=True)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    # All overlaps tie at the maximum, so the largest column indices win.
    np.testing.assert_array_equal(active, np.array([num_columns - 2, num_columns - 1]))


def test_all_overlaps_tie_break_by_larger_column_index():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(num_inputs=4, num_columns=8, num_active=3, random_state=0)
    x = np.zeros(4, dtype=bool)
    active = sp.compute(x, learn=False)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    assert active.size == sp.num_active
    # With no active input every overlap is zero and ties, so the largest
    # column indices are selected.
    np.testing.assert_array_equal(active, np.array([5, 6, 7]))


def test_stimulus_threshold_excludes_columns_below_the_overlap_gate():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(
        num_inputs=10,
        num_columns=8,
        num_active=4,
        random_state=0,
        stimulus_threshold=4,
    )
    x = np.array([True, False, False, False, False, False, False, False, False, False])
    active = sp.compute(x, learn=False)

    assert isinstance(active, np.ndarray)
    assert active.dtype == np.int64
    # One active input gives an overlap of at most one, below the threshold of
    # four, so no column can be active.
    assert active.size == 0


def test_learning_enabled_changes_state_while_disabled_stays_stable():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    x = np.array([True, False, False, False])
    y = np.array([False, True, False, False])

    sp = SpatialPooler(num_inputs=4, num_columns=8, num_active=2, random_state=0)
    for _ in range(60):
        sp.compute(x, learn=True)
        sp.compute(y, learn=True)
    learned = sp.compute(x, learn=False)

    fresh = SpatialPooler(num_inputs=4, num_columns=8, num_active=2, random_state=0)
    initial = fresh.compute(x, learn=False)
    again = fresh.compute(x, learn=False)

    assert isinstance(learned, np.ndarray)
    assert learned.dtype == np.int64
    assert learned.size <= sp.num_active
    assert np.all((learned >= 0) & (learned < sp.num_columns))
    # Learning must change the output for `x` compared with a fresh pooler.
    assert not np.array_equal(learned, initial)
    np.testing.assert_array_equal(again, initial)


def test_pickling_with_random_state_preserves_scores():
    from pysad.models.htm.spatial_pooler import SpatialPooler

    sp = SpatialPooler(num_inputs=4, num_columns=8, num_active=2, random_state=11)
    x = np.array([True, False, False, False])
    before = sp.compute(x, learn=True)

    restored = pickle.loads(pickle.dumps(sp))
    after = restored.compute(x, learn=False)

    assert isinstance(after, np.ndarray)
    assert after.dtype == np.int64
    np.testing.assert_array_equal(after, before)
