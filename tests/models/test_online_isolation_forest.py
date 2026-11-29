"""Public-behavior tests for OnlineIsolationForest branches beyond shared contracts."""

from __future__ import annotations

import numpy as np
import pytest

from pysad.models import OnlineIsolationForest


@pytest.mark.parametrize("branching_factor", [2, 3])
def test_online_isolation_forest_branching_and_forgetting(branching_factor: int) -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=8,
        max_leaf_samples=4,
        window_size=40,
        branching_factor=branching_factor,
        subsample=0.8,
        random_state=0,
    )
    normal = rng.normal(0.0, 0.3, size=(60, 3))
    for x in normal:
        model.fit_partial(x)

    outlier = np.array([8.0, 8.0, 8.0])
    assert model.score_partial(outlier) > model.score_partial(np.zeros(3))

    # Shift stream to new regime; bounded window forgets old regime
    shifted = rng.normal(8.0, 0.3, size=(80, 3))
    for x in shifted:
        model.fit_partial(x)
    assert model.score_partial(np.zeros(3)) > model.score_partial(outlier)


def test_online_isolation_forest_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        OnlineIsolationForest(num_trees=0)
    with pytest.raises(ValueError):
        OnlineIsolationForest(branching_factor=1)
    with pytest.raises(ValueError):
        OnlineIsolationForest(window_size=0)
    with pytest.raises(ValueError):
        OnlineIsolationForest(subsample=0.0)
