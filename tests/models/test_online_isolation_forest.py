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

    # Shift stream to new regime; bounded window forgets old regime.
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
        OnlineIsolationForest(subsample=0.0)
    with pytest.raises(ValueError):
        OnlineIsolationForest(subsample=1.5)
    with pytest.raises(ValueError):
        OnlineIsolationForest(max_leaf_samples=0)
    with pytest.raises(ValueError):
        OnlineIsolationForest(growth_criterion="invalid")
    with pytest.raises(ValueError):
        OnlineIsolationForest(split="invalid")


def test_online_isolation_forest_large_tree_expands_packed_cap() -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=4,
        max_leaf_samples=2,
        window_size=200,
        branching_factor=2,
        subsample=1.0,
        random_state=0,
    )
    for _ in range(250):
        model.fit_partial(rng.normal(0.0, 0.5, size=5))

    outlier = np.full(5, 8.0)
    inlier = np.zeros(5)
    assert model.score_partial(outlier) > model.score_partial(inlier)


def test_online_isolation_forest_explain_with_shallow_tree() -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=4,
        max_leaf_samples=100,
        window_size=10,
        branching_factor=2,
        subsample=1.0,
        random_state=0,
    )
    for _ in range(5):
        model.fit_partial(rng.normal(0.0, 0.1, size=3))
    attr = model.explain_partial(rng.normal(0.0, 0.1, size=3))
    assert attr.shape == (3,)
    assert np.all(attr == 0.0)


def test_online_isolation_forest_score_unselected_nonbinary_tree() -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=6,
        max_leaf_samples=8,
        window_size=20,
        branching_factor=3,
        subsample=0.15,
        random_state=1,
    )
    for _ in range(8):
        model.fit_partial(rng.normal(0.0, 0.5, size=3))
    score = model.score_partial(rng.normal(0.0, 0.5, size=3))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_growth_criterion_fixed() -> None:
    """Fixed growth criterion learns and isolates outliers."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=50,
        growth_criterion="fixed",
        random_state=0,
    )
    for x in rng.normal(0.0, 0.3, size=(80, 3)):
        model.fit_partial(x)

    outlier = np.array([8.0, 8.0, 8.0])
    assert model.score_partial(outlier) > model.score_partial(np.zeros(3))


def test_online_isolation_forest_explain_partial_non_binary() -> None:
    """explain_partial returns zeros for non-binary trees."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=8,
        max_leaf_samples=4,
        window_size=40,
        branching_factor=3,
        random_state=0,
    )
    for x in rng.normal(0.0, 0.3, size=(60, 3)):
        model.fit_partial(x)

    shap = model.explain_partial(np.array([0.5, 0.5, 0.5]))
    assert shap.shape == (3,)
    assert np.all(shap == 0.0)
