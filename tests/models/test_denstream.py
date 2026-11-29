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
