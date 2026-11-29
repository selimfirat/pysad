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
    ],
)
def test_denstream_invalid_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DenStream(**kwargs)
