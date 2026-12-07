"""Public-behavior tests for DenStream clustering, fading, and pruning."""

from __future__ import annotations

import numpy as np
import pytest

from pysad.models import DenStream


def test_denstream_clusters_and_forgets_old_regime() -> None:
    rng = np.random.default_rng(0)
    model = DenStream(decaying_factor=0.05, beta=0.5, mu=3.0, epsilon=1.5, init_samples=30)
    for x in rng.normal(0.0, 0.2, size=(120, 3)):
        model.fit_partial(x)

    s_norm = model.score_partial(np.zeros(3))
    s_anom = model.score_partial(np.array([10.0, 10.0, 10.0]))
    assert s_anom > s_norm

    # Shift to new cluster far away; old cluster fades and is pruned
    for x in rng.normal(10.0, 0.2, size=(150, 3)):
        model.fit_partial(x)
    assert model.score_partial(np.array([10.0, 10.0, 10.0])) < model.score_partial(np.zeros(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"decaying_factor": -0.1},
        {"beta": 0.0},
        {"beta": 1.5},
        {"mu": 0.0},
        {"epsilon": 0.0},
        {"decaying_factor": 1.1},
        {"init_samples": 0},
        {"stream_speed": 0},
    ],
)
def test_denstream_invalid_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DenStream(**kwargs)


@pytest.mark.parametrize("init_samples", [1, 2])
def test_sparse_initialization_scores(init_samples: int) -> None:
    model = DenStream(init_samples=init_samples, epsilon=1.0)
    assert model.score_partial(np.array([0.0])) == 0.0
    for x in range(init_samples):
        model.fit_partial(np.array([10.0 * x]))

    assert model.score_partial(np.array([0.0])) == 0.5
    assert model.score_partial(np.array([0.5])) == 0.75
    assert model.score_partial(np.array([1.0])) == 1.0
    assert model.score_partial(np.array([20.0])) == 1.0


def test_initialization_expands_density_neighborhood() -> None:
    model = DenStream(init_samples=3, epsilon=1.0, mu=2, beta=0.75)
    model.fit(np.array([[0.0], [0.9], [1.8]]))

    assert model.score_partial(np.array([0.9])) == pytest.approx(0.0, abs=1e-15)
    assert model.score_partial(np.array([1.4])) == pytest.approx(0.5)


def test_initialization_keeps_isolated_points_as_outliers() -> None:
    model = DenStream(init_samples=4, epsilon=1.0)
    model.fit(np.array([[0.0], [0.0], [0.0], [10.0]]))

    assert model.score_partial(np.array([0.5])) == 0.5
    assert model.score_partial(np.array([10.5])) == 0.75
    assert model.score_partial(np.array([20.0])) == 1.0


def test_outlier_promotes_only_above_core_threshold() -> None:
    model = DenStream(init_samples=1, epsilon=1.0, beta=0.5, mu=4, stream_speed=100)
    model.fit_partial(np.array([0.0]))
    assert model.score_partial(np.array([0.0])) == 0.5
    model.fit_partial(np.array([0.0]))
    assert model.score_partial(np.array([0.0])) == 0.5
    model.fit_partial(np.array([0.0]))
    assert model.score_partial(np.array([0.0])) == 0.0


def test_online_center_uses_faded_weights() -> None:
    model = DenStream(init_samples=1, epsilon=1.0, decaying_factor=1.0, mu=2.5)
    model.fit_partial(np.array([0.0]))
    model.fit_partial(np.array([0.6]))

    # The first point has weight 0.5. The new point has weight 1.0.
    assert model.score_partial(np.array([0.4])) == pytest.approx(0.0, abs=1e-15)
    assert model.score_partial(np.array([0.9])) == pytest.approx(0.5)


@pytest.mark.parametrize("init_samples", [1, 3])
def test_pruning_forgets_untouched_clusters(init_samples: int) -> None:
    model = DenStream(
        init_samples=init_samples,
        epsilon=1.0,
        decaying_factor=1.0,
        prune_interval=1,
    )
    model.fit(np.zeros((init_samples, 1)))
    expected = 0.5 if init_samples == 1 else 0.0
    assert model.score_partial(np.array([0.0])) == expected

    for _ in range(3):
        model.fit_partial(np.array([10.0]))
    assert model.score_partial(np.array([0.0])) == 1.0
    assert model.score_partial(np.array([10.0])) < 1.0


def test_initialization_expansion_stops_at_border_points() -> None:
    # 0.9 is within epsilon of the seed 0.0, but it has fewer than mu
    # neighbors, so expansion stops at it instead of growing through it.
    model = DenStream(init_samples=4, epsilon=1.0, mu=3)
    model.fit(np.array([[0.0], [0.9], [-0.9], [10.0]]))

    assert model.score_partial(np.array([0.0])) == 0.0
    assert model.score_partial(np.array([10.0])) == 0.5


def test_pruning_skips_outlier_rule_when_denominator_vanishes() -> None:
    # A vanishing decaying factor makes 2^(-lambda * T_p) round to exactly 1.0,
    # so the prune denominator is zero and pruning skips the outlier weight rule
    # instead of dividing by zero.
    model = DenStream(
        init_samples=2,
        epsilon=1.0,
        decaying_factor=1e-320,
        prune_interval=1,
    )
    model.fit(np.zeros((2, 1)))
    for _ in range(10):
        model.fit_partial(np.array([0.0]))

    # Repeated inserts merge into the cluster at 0.0 and promote it to a
    # p-micro-cluster once its weight passes the core threshold.
    assert model.score_partial(np.array([0.0])) == 0.0


def test_reused_input_buffer_matches_distinct_rows() -> None:
    rng = np.random.default_rng(0)
    stream = np.vstack(
        [
            rng.normal(0.0, 0.3, size=(14, 3)),
            np.array([[10.0, 10.0, 10.0]]),
            rng.normal(0.0, 0.3, size=(20, 3)),
            rng.normal(5.0, 0.3, size=(10, 3)),
        ]
    )
    direct = DenStream(decaying_factor=0.05, epsilon=1.5, beta=0.5, mu=3.0, init_samples=15)
    reused = DenStream(decaying_factor=0.05, epsilon=1.5, beta=0.5, mu=3.0, init_samples=15)

    direct_scores = [direct.fit_score_partial(row.copy()) for row in stream]

    buf = np.empty(stream.shape[1], dtype=np.float64)
    reused_scores = []
    for row in stream:
        buf[:] = row
        reused_scores.append(reused.fit_score_partial(buf))

    np.testing.assert_array_equal(reused_scores, direct_scores)
    assert direct.score_partial(np.zeros(3)) == reused.score_partial(np.zeros(3))
    assert direct.score_partial(np.array([10.0, 10.0, 10.0])) == reused.score_partial(
        np.array([10.0, 10.0, 10.0])
    )
