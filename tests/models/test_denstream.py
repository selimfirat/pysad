"""Stateful property tests for the DenStream detector contract.

The tests model initialization, online updates, and read-only scoring as one state machine. They
also compare the model with a fresh replay of the same fitted stream.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule

from pysad.models import DenStream

MAX_SCORE = 1.5
POINT_VALUES = st.one_of(
    st.sampled_from(
        [
            -1_000_000.0,
            -100.0,
            -10.0,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            10.0,
            100.0,
            1_000_000.0,
        ]
    ),
    st.floats(
        min_value=-1_000_000.0,
        max_value=1_000_000.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
POINT = st.tuples(POINT_VALUES, POINT_VALUES).map(
    lambda values: np.asarray(values, dtype=np.float64)
)
LABEL = st.integers(min_value=0, max_value=1)

STATEFUL_SETTINGS = settings(
    max_examples=10,
    stateful_step_count=30,
    deadline=None,
    database=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


class _DenStreamParams(TypedDict):
    """Constructor arguments for :class:`~pysad.models.DenStream` used across state transitions."""

    init_samples: int
    stream_speed: int
    epsilon: float
    decaying_factor: float
    beta: float
    mu: float
    prune_interval: int


@STATEFUL_SETTINGS
class _DenStreamStateMachine(RuleBasedStateMachine):
    """Check DenStream while initialization and online updates change its state."""

    def __init__(self) -> None:
        super().__init__()
        self.model = DenStream(init_samples=2)
        self.params: _DenStreamParams = {
            "init_samples": 2,
            "stream_speed": 1,
            "epsilon": 1.5,
            "decaying_factor": 0.05,
            "beta": 0.5,
            "mu": 3.0,
            "prune_interval": 1,
        }
        self.history: list[tuple[np.ndarray, int]] = []
        self.fit_score_results: dict[int, float] = {}

    @initialize(
        init_samples=st.integers(min_value=2, max_value=5),
        stream_speed=st.integers(min_value=1, max_value=3),
        epsilon=st.sampled_from((0.5, 1.0, 1.5)),
        decaying_factor=st.sampled_from((0.05, 0.1, 0.2)),
        prune_interval=st.integers(min_value=1, max_value=3),
    )
    def setup(
        self,
        init_samples: int,
        stream_speed: int,
        epsilon: float,
        decaying_factor: float,
        prune_interval: int,
    ) -> None:
        """Create the model and complete its initialization phase."""
        self.params = {
            "init_samples": init_samples,
            "stream_speed": stream_speed,
            "epsilon": epsilon,
            "decaying_factor": decaying_factor,
            "beta": 0.5,
            "mu": 3.0,
            "prune_interval": prune_interval,
        }
        self.model = DenStream(**self.params)
        self.history = []
        self.fit_score_results = {}

        for index in range(init_samples):
            point = np.zeros(2, dtype=np.float64)
            # Later points differ, so a changed first point changes the learned state.
            if index > 0:
                point.fill(1_000_000.0)
            saved_point = point.copy()
            label = index % 2

            assert self.model.score_partial(point) == 0.0
            assert self.model.fit_partial(point, label) is self.model
            np.testing.assert_array_equal(point, saved_point)
            self.history.append((saved_point, label))
            assert self.model.initialized_ == (index + 1 >= init_samples)

        self._assert_lifecycle()
        self._assert_matches_replay(np.zeros(2, dtype=np.float64))

    def _replay_model(self) -> DenStream:
        """Return a fresh model fitted with the same points in the same order."""
        model = DenStream(**self.params)
        for point, label in self.history:
            model.fit_partial(point.copy(), label)
        return model

    def _state_summary(self) -> tuple[int, bool, int, int]:
        """Return the public state that scoring must not change."""
        return (
            self.model.timestamp_,
            self.model.initialized_,
            len(self.model.p_micro_clusters_),
            len(self.model.o_micro_clusters_),
        )

    def _assert_lifecycle(self) -> None:
        """Check the initialization and timestamp transitions."""
        num_fitted = len(self.history)
        init_samples = int(self.params["init_samples"])
        stream_speed = int(self.params["stream_speed"])

        assert self.model.initialized_ == (num_fitted >= init_samples)
        assert self.model.timestamp_ == num_fitted // stream_speed - 1

    def _assert_score(self, score: float) -> None:
        """Check the public score type, range, and stability."""
        assert type(score) is float
        assert np.isfinite(score)
        assert 0.0 <= score <= MAX_SCORE

    def _assert_matches_replay(self, probe: np.ndarray) -> None:
        """Check that the model has the same state and score as a fresh replay."""
        replay = self._replay_model()
        assert self._state_summary() == (
            replay.timestamp_,
            replay.initialized_,
            len(replay.p_micro_clusters_),
            len(replay.o_micro_clusters_),
        )

        score = self.model.score_partial(probe.copy())
        expected = replay.score_partial(probe.copy())
        assert score == expected

    @rule(point=POINT, label=LABEL)
    def fit_partial(self, point: np.ndarray, label: int) -> None:
        """Fit one instance without scoring it first."""
        point = np.asarray(point, dtype=np.float64).copy()
        saved_point = point.copy()

        assert self.model.fit_partial(point, label) is self.model
        np.testing.assert_array_equal(point, saved_point)
        self.history.append((saved_point, label))
        self._assert_lifecycle()
        self._assert_matches_replay(saved_point)

    @rule(point=POINT)
    def score_partial(self, point: np.ndarray) -> None:
        """Score one instance without changing the model state."""
        point = np.asarray(point, dtype=np.float64).copy()
        saved_point = point.copy()
        state_before = self._state_summary()

        score = self.model.score_partial(point)

        np.testing.assert_array_equal(point, saved_point)
        assert self._state_summary() == state_before
        self._assert_score(score)
        self._assert_matches_replay(saved_point)

    @rule(point=POINT, label=LABEL)
    def fit_score_partial(self, point: np.ndarray, label: int) -> None:
        """Score one instance before fitting it."""
        point = np.asarray(point, dtype=np.float64).copy()
        saved_point = point.copy()
        replay = self._replay_model()
        expected = replay.score_partial(point.copy())

        score = self.model.fit_score_partial(point, label)

        np.testing.assert_array_equal(point, saved_point)
        self._assert_score(score)
        assert score == expected

        index = len(self.history)
        self.fit_score_results[index] = score
        self.history.append((saved_point, label))
        self._assert_lifecycle()
        self._assert_matches_replay(saved_point)

    @rule()
    def check_batch_and_sequential_scores(self) -> None:
        """Check batch parity and the scores returned by earlier state transitions."""
        if not self.history:
            return

        X = np.vstack([point for point, _ in self.history])
        y = np.asarray([label for _, label in self.history], dtype=np.int64)

        batch_scores = DenStream(**self.params).fit_score(X, y)
        sequential_model = DenStream(**self.params)
        sequential_scores = [
            sequential_model.fit_score_partial(point, label) for point, label in self.history
        ]

        np.testing.assert_allclose(batch_scores, sequential_scores, rtol=0.0, atol=0.0)
        for index, score in self.fit_score_results.items():
            assert score == sequential_scores[index]

        self._assert_matches_replay(np.zeros(2, dtype=np.float64))


TestDenStreamStateMachine = _DenStreamStateMachine.TestCase


def test_denstream_microcluster_calc_creation_weight() -> None:
    """Test calc_creation_weight method of _DenStreamMicroCluster."""
    import numpy as np

    from pysad.models.denstream import _DenStreamMicroCluster

    mc = _DenStreamMicroCluster(np.array([1.0, 2.0], dtype=np.float64), 0, 0.05)
    weight = mc.calc_creation_weight(1)
    expected = mc.weight * mc._creation_fading_factor(1)
    assert weight == expected
    assert np.isfinite(weight)


def test_denstream_microcluster_merge() -> None:
    """Test merge method of _DenStreamMicroCluster."""
    import numpy as np

    from pysad.models.denstream import _DenStreamMicroCluster

    # Test merge where self.creation_time > other.creation_time (line 104)
    mc1 = _DenStreamMicroCluster(np.array([1.0, 2.0], dtype=np.float64), 5, 0.05)  # created at t=5
    mc2 = _DenStreamMicroCluster(np.array([3.0, 4.0], dtype=np.float64), 1, 0.05)  # created at t=1

    # Merge mc2 into mc1 at timestamp 10
    mc1.merge(mc2, 10)

    # Check that the merge updated the statistics
    assert mc1.weight > 1.0
    assert mc1.last_edit_time == 10
    # creation_time should be the minimum of both (mc2's creation_time=1)
    assert mc1.creation_time == 1
    assert mc1._center is None  # Center should be invalidated

    # Center should be computable
    center = mc1.center
    assert center.shape == (2,)
    assert np.all(np.isfinite(center))

    # Test merge where self.creation_time <= other.creation_time (line 104 not taken)
    mc3 = _DenStreamMicroCluster(np.array([1.0, 2.0], dtype=np.float64), 1, 0.05)
    mc4 = _DenStreamMicroCluster(np.array([3.0, 4.0], dtype=np.float64), 5, 0.05)
    mc3.merge(mc4, 10)
    assert mc3.creation_time == 1  # Unchanged


def test_denstream_init_validation_decaying_factor() -> None:
    """Test DenStream validation for decaying_factor."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="decaying_factor must be in \\(0, 1\\]"):
        DenStream(decaying_factor=0.0)
    with pytest.raises(ValueError, match="decaying_factor must be in \\(0, 1\\]"):
        DenStream(decaying_factor=1.5)
    with pytest.raises(ValueError, match="decaying_factor must be in \\(0, 1\\]"):
        DenStream(decaying_factor=-0.1)


def test_denstream_init_validation_epsilon() -> None:
    """Test DenStream validation for epsilon."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="epsilon must be positive"):
        DenStream(epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon must be positive"):
        DenStream(epsilon=-1.0)


def test_denstream_init_validation_beta() -> None:
    """Test DenStream validation for beta."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="beta must be in \\(0, 1\\]"):
        DenStream(beta=0.0)
    with pytest.raises(ValueError, match="beta must be in \\(0, 1\\]"):
        DenStream(beta=1.5)
    with pytest.raises(ValueError, match="beta must be in \\(0, 1\\]"):
        DenStream(beta=-0.1)


def test_denstream_init_validation_beta_mu() -> None:
    """Test DenStream validation for beta * mu > 1."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="beta \\* mu must be > 1"):
        DenStream(beta=0.5, mu=2.0)  # product is 1.0
    with pytest.raises(ValueError, match="beta \\* mu must be > 1"):
        DenStream(beta=0.3, mu=3.0)  # product is 0.9


def test_denstream_init_validation_init_samples() -> None:
    """Test DenStream validation for init_samples."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="init_samples must be >= 1"):
        DenStream(init_samples=0)
    with pytest.raises(ValueError, match="init_samples must be >= 1"):
        DenStream(init_samples=-1)


def test_denstream_init_validation_stream_speed() -> None:
    """Test DenStream validation for stream_speed."""
    import pytest

    from pysad.models import DenStream

    with pytest.raises(ValueError, match="stream_speed must be >= 1"):
        DenStream(stream_speed=0)
    with pytest.raises(ValueError, match="stream_speed must be >= 1"):
        DenStream(stream_speed=-1)


def test_denstream_get_nearest_cluster_empty() -> None:
    """Test _get_nearest_cluster with empty cluster list."""
    import numpy as np

    from pysad.models import DenStream

    model = DenStream(init_samples=2)
    idx, cluster, dist = model._get_nearest_cluster(np.array([0.0, 0.0]), [])
    assert idx is None
    assert cluster is None
    assert dist == float("inf")


def test_denstream_get_nearest_cluster_nan_center() -> None:
    """Test _get_nearest_cluster with cluster that has NaN center (line 269)."""
    import numpy as np

    from pysad.models import DenStream
    from pysad.models.denstream import _DenStreamMicroCluster

    model = DenStream(init_samples=2)
    # Create a cluster with NaN center by corrupting linear_sum
    mc = _DenStreamMicroCluster(np.array([1.0, 2.0], dtype=np.float64), 0, 0.05)
    mc.linear_sum = np.array([np.nan, np.nan], dtype=np.float64)
    mc._center = None  # Invalidate cache

    idx, cluster, dist = model._get_nearest_cluster(np.array([0.0, 0.0]), [mc])
    assert idx is None
    assert cluster is None
    assert dist == float("inf")


def test_denstream_prune_clusters_denom_zero() -> None:
    """Test _prune_clusters when denom is close to zero (prune_interval=0)."""
    import numpy as np

    from pysad.models import DenStream

    # prune_interval=0 makes denom = 2^0 - 1 = 0
    model = DenStream(init_samples=2, prune_interval=0)
    model.fit_partial(np.array([0.0, 0.0], dtype=np.float64))
    model.fit_partial(np.array([10.0, 10.0], dtype=np.float64))

    # Manually set timestamp to trigger pruning
    model.timestamp_ = 5
    # This should not raise and should return early
    model._prune_clusters()

    # Clusters should remain unchanged since pruning returned early
    assert len(model.o_micro_clusters_) == 2


def test_denstream_expand_cluster_insufficient_neighbors() -> None:
    """Test _expand_cluster when a point has insufficient neighbors (line 323)."""
    import numpy as np

    from pysad.models import DenStream

    # Configure so that point 0 is a core point (mu=3), but point 2 has only 2 neighbors
    # Point 0 at origin, point 1 at (0.4, 0), point 2 at (0, 0.4), point 3 at (0.8, 0)
    # epsilon=0.5: point 0 has neighbors [0,1,2] (3 points)
    # point 2 has neighbors [0,2] only (2 points < mu=3)
    model = DenStream(init_samples=4, epsilon=0.5, mu=3)
    points = np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.4], [0.8, 0.0]], dtype=np.float64)
    labels = np.full(4, -1, dtype=int)
    # Neighbors of point 0 within epsilon=0.5
    seed_neighbors = np.array([0, 1, 2], dtype=int)

    model._expand_cluster(points, labels, seed_neighbors, 0)

    # All points 0, 1, 2 should be in cluster 0
    # Point 3 is not reached because point 2 doesn't have enough neighbors to expand
    assert labels[0] == 0
    assert labels[1] == 0
    assert labels[2] == 0
    # Point 3 might be labeled if point 1 expands to it (point 1 has neighbors [0,1,3])
    # But the test is mainly to trigger line 323 for point 2


def test_denstream_initialize_clusters_single_point() -> None:
    """Test _initialize_clusters with only 1 buffered point."""
    import numpy as np

    from pysad.models import DenStream

    model = DenStream(init_samples=1)
    model.fit_partial(np.array([0.0, 0.0], dtype=np.float64))

    # With init_samples=1, initialization happens immediately
    # But the buffer has only 1 point, so it becomes an o-micro-cluster
    assert model.initialized_
    assert len(model.p_micro_clusters_) == 0
    assert len(model.o_micro_clusters_) == 1


def test_denstream_initialize_clusters_two_points_no_core() -> None:
    """Test _initialize_clusters with 2 points but no core cluster forms."""
    import numpy as np

    from pysad.models import DenStream

    # epsilon small, mu=3 so 2 points can't form a core cluster
    model = DenStream(init_samples=2, epsilon=0.1, mu=3)
    model.fit_partial(np.array([0.0, 0.0], dtype=np.float64))
    model.fit_partial(np.array([10.0, 10.0], dtype=np.float64))

    assert model.initialized_
    assert len(model.p_micro_clusters_) == 0
    assert len(model.o_micro_clusters_) == 2
