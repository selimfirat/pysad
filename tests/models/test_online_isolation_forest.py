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
    with pytest.raises(ValueError):
        OnlineIsolationForest(max_leaf_samples=0)
    with pytest.raises(ValueError):
        OnlineIsolationForest(growth_criterion="invalid")
    with pytest.raises(ValueError):
        OnlineIsolationForest(split="invalid")


def test_online_isolation_forest_predict_before_fit() -> None:
    model = OnlineIsolationForest(num_trees=2, random_state=0)
    x = np.zeros(3, dtype=np.float64)
    score = model.score_partial(x)
    assert score == 0.0


def test_online_isolation_forest_explain_non_binary_tree() -> None:
    model = OnlineIsolationForest(num_trees=2, branching_factor=3, random_state=0)
    x = np.zeros(3, dtype=np.float64)
    attr = model.explain_partial(x)
    assert attr.shape == (3,)
    assert np.all(attr == 0.0)


def test_online_isolation_forest_explain_nan() -> None:
    model = OnlineIsolationForest(num_trees=2, random_state=0)
    model.fit_partial(np.zeros(3, dtype=np.float64))
    x = np.array([np.nan, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="OnlineIsolationForest does not accept NaN values"):
        model.explain_partial(x)


def test_online_isolation_forest_explanatory_anomaly() -> None:
    rng = np.random.default_rng(42)
    model = OnlineIsolationForest(num_trees=10, max_leaf_samples=4, random_state=0)
    for _ in range(100):
        x = rng.normal(0.0, 0.5, size=3)
        model.fit_partial(x)
    x_outlier = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    attr = model.explain_partial(x_outlier)
    assert attr.shape == (3,)
    assert np.all(np.isfinite(attr))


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
        x = rng.normal(0.0, 0.5, size=5)
        model.fit_partial(x)
    scores = [model.score_partial(rng.normal(0.0, 0.5, size=5)) for _ in range(10)]
    assert all(np.isfinite(s) for s in scores)


def test_online_isolation_forest_forgets_without_selection() -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=4,
        max_leaf_samples=4,
        window_size=20,
        subsample=0.5,
        random_state=0,
    )
    for _ in range(30):
        x = rng.normal(0.0, 0.3, size=4)
        model.fit_partial(x)
    x_test = rng.normal(0.0, 0.5, size=4)
    score = model.score_partial(x_test)
    assert np.isfinite(score)


def test_online_isolation_forest_pickle_with_default_rng() -> None:
    model = OnlineIsolationForest(num_trees=4, random_state=None)
    for _ in range(50):
        model.fit_partial(np.zeros(3, dtype=np.float64))
    state = model.__getstate__()
    assert state["rng_"] is None


def test_online_isolation_forest_pickle_roundtrip() -> None:
    import pickle

    model1 = OnlineIsolationForest(num_trees=4, random_state=42)
    for _ in range(50):
        model1.fit_partial(np.zeros(3, dtype=np.float64))
    score1 = model1.score_partial(np.zeros(3, dtype=np.float64))

    pickled = pickle.dumps(model1)
    model2 = pickle.loads(pickled)
    score2 = model2.score_partial(np.zeros(3, dtype=np.float64))

    assert np.isfinite(score2)
    assert score1 == pytest.approx(score2)


def test_online_isolation_forest_explains_with_large_tree() -> None:
    rng = np.random.default_rng(42)
    model = OnlineIsolationForest(num_trees=10, max_leaf_samples=4, random_state=0)
    for _ in range(100):
        x = rng.normal(0.0, 0.5, size=3)
        model.fit_partial(x)
    x_outlier = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    attr = model.explain_partial(x_outlier)
    assert attr.shape == (3,)
    assert np.all(np.isfinite(attr))


def test_online_isolation_forest_score_binary_max_depth_zero() -> None:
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
        x = rng.normal(0.0, 0.1, size=3)
        model.fit_partial(x)
    x_test = rng.normal(0.0, 0.1, size=3)
    score = model.score_partial(x_test)
    assert np.isfinite(score)


def test_online_isolation_forest_explain_after_window_forgets_all() -> None:
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=4,
        max_leaf_samples=8,
        window_size=10,
        branching_factor=2,
        subsample=1.0,
        random_state=0,
    )
    for _ in range(15):
        x = rng.normal(0.0, 0.1, size=3)
        model.fit_partial(x)
    x_test = rng.normal(0.0, 0.1, size=3)
    attr = model.explain_partial(x_test)
    assert attr.shape == (3,)
    assert np.all(np.isfinite(attr))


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
        x = rng.normal(0.0, 0.1, size=3)
        model.fit_partial(x)
    x_test = rng.normal(0.0, 0.1, size=3)
    attr = model.explain_partial(x_test)
    assert attr.shape == (3,)
    assert np.all(np.isfinite(attr))


def test_online_isolation_forest_score_unselected_nonbinary_tree() -> None:
    # A tree that was never subsampled keeps a None root. Scoring a non-binary
    # forest still returns a finite score because predict_one yields zero depth
    # for that tree.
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
    assert np.isfinite(score)


def test_online_isolation_forest_explain_unselected_binary_tree() -> None:
    # A tree that was never subsampled keeps a None root. Explaining a binary
    # forest still returns finite SHAP values because that tree contributes no
    # cover fractions.
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=6,
        max_leaf_samples=8,
        window_size=20,
        branching_factor=2,
        subsample=0.15,
        random_state=1,
    )
    for _ in range(8):
        model.fit_partial(rng.normal(0.0, 0.5, size=3))
    attr = model.explain_partial(rng.normal(0.0, 0.5, size=3))
    assert attr.shape == (3,)
    assert np.all(np.isfinite(attr))
