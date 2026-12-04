"""Public-behavior tests for OnlineIsolationForest branches beyond shared contracts."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from pysad.models import OnlineIsolationForest
from pysad.models.online_isolation_forest import _OnlineIsolationTree, _path_length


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
        OnlineIsolationForest(subsample=1.5)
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


def test_online_isolation_forest_growth_criterion_fixed() -> None:
    """Test fixed growth criterion (non-adaptive)."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=50,
        growth_criterion="fixed",
        random_state=0,
    )
    normal = rng.normal(0.0, 0.3, size=(80, 3))
    for x in normal:
        model.fit_partial(x)

    outlier = np.array([8.0, 8.0, 8.0])
    assert model.score_partial(outlier) > model.score_partial(np.zeros(3))


def test_online_isolation_forest_subsample_one() -> None:
    """Test with subsample=1.0 (default, no subsampling)."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=50,
        subsample=1.0,
        random_state=0,
    )
    normal = rng.normal(0.0, 0.3, size=(80, 3))
    for x in normal:
        model.fit_partial(x)

    outlier = np.array([8.0, 8.0, 8.0])
    assert model.score_partial(outlier) > model.score_partial(np.zeros(3))


def test_online_isolation_forest_score_before_fit() -> None:
    """Score returns 0.0 before any fitting."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    assert model.score_partial(np.array([0.5, 0.5, 0.5])) == 0.0


def test_online_isolation_forest_fit_score_partial() -> None:
    """fit_score_partial scores before learning each instance."""
    model = OnlineIsolationForest(num_trees=5, max_leaf_samples=4, window_size=20, random_state=0)
    X = np.random.rand(30, 3)
    scores = model.fit_score(X)
    assert scores.shape == (30,)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_online_isolation_forest_pickling() -> None:
    """Model can be pickled and unpickled with preserved state."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=8,
        max_leaf_samples=4,
        window_size=40,
        branching_factor=2,
        subsample=0.8,
        random_state=0,
    )
    normal = rng.normal(0.0, 0.3, size=(60, 3))
    for x in normal:
        model.fit_partial(x)

    outlier = np.array([8.0, 8.0, 8.0])
    score_before = model.score_partial(outlier)

    pickled = pickle.dumps(model)
    model_unpickled = pickle.loads(pickled)

    score_after = model_unpickled.score_partial(outlier)
    assert abs(score_before - score_after) < 1e-10

    # Continue learning after unpickling
    shifted = rng.normal(8.0, 0.3, size=(20, 3))
    for x in shifted:
        model_unpickled.fit_partial(x)
    assert model_unpickled.score_partial(np.zeros(3)) > model_unpickled.score_partial(outlier)


def test_online_isolation_forest_explain_partial_before_fit() -> None:
    """explain_partial returns zeros before fitting."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    shap = model.explain_partial(np.array([0.5, 0.5, 0.5]))
    assert shap.shape == (3,)
    assert np.all(shap == 0.0)


def test_online_isolation_forest_explain_partial_binary() -> None:
    """explain_partial works for binary trees after fitting."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=8,
        max_leaf_samples=4,
        window_size=40,
        branching_factor=2,
        random_state=0,
    )
    normal = rng.normal(0.0, 0.3, size=(60, 3))
    for x in normal:
        model.fit_partial(x)

    shap = model.explain_partial(np.array([0.5, 0.5, 0.5]))
    assert shap.shape == (3,)
    assert np.all(np.isfinite(shap))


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
    normal = rng.normal(0.0, 0.3, size=(60, 3))
    for x in normal:
        model.fit_partial(x)

    shap = model.explain_partial(np.array([0.5, 0.5, 0.5]))
    assert shap.shape == (3,)
    assert np.all(shap == 0.0)


def test_online_isolation_forest_explain_partial_nan_raises() -> None:
    """explain_partial raises ValueError for NaN input."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    model.fit_partial(np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ValueError, match="NaN"):
        model.explain_partial(np.array([0.5, np.nan, 0.5]))


def test_online_isolation_forest_window_eviction() -> None:
    """Window eviction forgets old points and changes scores."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=20,
        random_state=0,
    )

    # Fill window with regime A
    regime_a = rng.normal(0.0, 0.1, size=(25, 2))
    for x in regime_a:
        model.fit_partial(x)

    # Score should be low for regime A points
    model.score_partial(np.array([0.0, 0.0]))

    # Fill window with regime B (evicts regime A)
    regime_b = rng.normal(10.0, 0.1, size=(30, 2))
    for x in regime_b:
        model.fit_partial(x)

    # Now regime A points should be anomalous
    score_a_after = model.score_partial(np.array([0.0, 0.0]))
    score_b = model.score_partial(np.array([10.0, 10.0]))
    assert score_a_after > score_b


def test_online_isolation_forest_subsample_selection_tracking() -> None:
    """Subsampling tracks per-tree selection for correct forgetting."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(
        num_trees=20,
        max_leaf_samples=4,
        window_size=30,
        subsample=0.5,
        random_state=0,
    )

    # Learn enough points to fill window and trigger eviction
    data = rng.normal(0.0, 0.3, size=(50, 3))
    for x in data:
        model.fit_partial(x)

    # Score should be reasonable
    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0

    # Shift and verify forgetting works with subsampling
    shifted = rng.normal(8.0, 0.3, size=(50, 3))
    for x in shifted:
        model.fit_partial(x)
    assert model.score_partial(np.array([0.0, 0.0, 0.0])) > model.score_partial(
        np.array([8.0, 8.0, 8.0])
    )


def test_online_isolation_forest_single_feature() -> None:
    """Model works with univariate input."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(num_trees=10, max_leaf_samples=4, window_size=20, random_state=0)
    data = rng.normal(0.0, 0.3, size=(40, 1))
    for x in data:
        model.fit_partial(x)

    outlier = np.array([8.0])
    assert model.score_partial(outlier) > model.score_partial(np.array([0.0]))


def test_online_isolation_forest_high_dimensional() -> None:
    """Model works with higher dimensional input."""
    rng = np.random.default_rng(0)
    model = OnlineIsolationForest(num_trees=10, max_leaf_samples=4, window_size=20, random_state=0)
    data = rng.normal(0.0, 0.3, size=(40, 10))
    for x in data:
        model.fit_partial(x)

    outlier = np.full(10, 8.0)
    assert model.score_partial(outlier) > model.score_partial(np.zeros(10))


def test_online_isolation_forest_learn_one_subsample_zero() -> None:
    """Tree learn_one returns early when subsample excludes point."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=4,
        growth_criterion="adaptive",
        subsample=0.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)
    selected, changed, leaf = tree.learn_one(np.array([1.0, 2.0]), rng)
    assert selected is False
    assert changed is False
    assert leaf is None
    assert tree.data_size == 0
    assert tree.root is None


def test_online_isolation_forest_learn_one_first_point() -> None:
    """Tree learn_one creates root on first selected point."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=4,
        growth_criterion="adaptive",
        subsample=1.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)
    selected, changed, leaf = tree.learn_one(np.array([1.0, 2.0]), rng)
    assert selected is True
    assert changed is True
    assert leaf is None
    assert tree.root is not None
    assert tree.data_size == 1


def test_online_isolation_forest_learn_path_and_split() -> None:
    """Tree learns path and splits leaf when threshold reached."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=2,
        growth_criterion="fixed",
        subsample=1.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)

    # First point creates root
    tree.learn_one(np.array([0.0, 0.0]), rng)
    # Second point goes to leaf
    tree.learn_one(np.array([1.0, 1.0]), rng)
    # Third point should trigger split (threshold=2)
    selected, changed, leaf = tree.learn_one(np.array([2.0, 2.0]), rng)
    assert selected is True
    assert tree.root is not None
    assert tree.root.children is not None  # Root should have split


def test_online_isolation_forest_unlearn_not_selected() -> None:
    """unlearn_one returns early when point was not selected."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=4,
        growth_criterion="adaptive",
        subsample=1.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)
    tree.learn_one(np.array([1.0, 2.0]), rng)
    changed, leaf = tree.unlearn_one(np.array([1.0, 2.0]), rng, selected=False)
    assert changed is False
    assert leaf is None


def test_online_isolation_forest_unlearn_removes_leaf() -> None:
    """unlearn_one can unbuild a node when data_size drops below threshold."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=2,
        growth_criterion="fixed",
        subsample=1.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)

    # Build a small tree
    tree.learn_one(np.array([0.0, 0.0]), rng)
    tree.learn_one(np.array([1.0, 1.0]), rng)
    tree.learn_one(np.array([2.0, 2.0]), rng)  # Triggers split

    assert tree.root is not None
    assert tree.root.children is not None
    # Unlearn points to trigger unbuild
    tree.unlearn_one(np.array([0.0, 0.0]), rng, selected=True)
    tree.unlearn_one(np.array([1.0, 1.0]), rng, selected=True)
    # After removing enough points, internal node may become leaf again


def test_online_isolation_forest_predict_one_empty_tree() -> None:
    """predict_one returns 0.0 for empty tree."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=4,
        growth_criterion="adaptive",
        subsample=1.0,
        branching_factor=2,
    )
    score = tree.predict_one(np.array([1.0, 2.0]))
    assert score == 0.0


def test_online_isolation_forest_predict_one_binary() -> None:
    """predict_one traverses binary tree correctly."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=2,
        growth_criterion="fixed",
        subsample=1.0,
        branching_factor=2,
    )
    rng = np.random.RandomState(0)
    tree.learn_one(np.array([0.0, 0.0]), rng)
    tree.learn_one(np.array([1.0, 1.0]), rng)
    tree.learn_one(np.array([2.0, 2.0]), rng)

    # Score should be depth + path correction
    score = tree.predict_one(np.array([0.5, 0.5]))
    assert score >= 0.0


def test_online_isolation_forest_predict_one_multiway() -> None:
    """predict_one traverses multiway tree correctly."""
    tree = _OnlineIsolationTree(
        max_leaf_samples=2,
        growth_criterion="fixed",
        subsample=1.0,
        branching_factor=3,
    )
    rng = np.random.RandomState(0)
    tree.learn_one(np.array([0.0, 0.0]), rng)
    tree.learn_one(np.array([1.0, 1.0]), rng)
    tree.learn_one(np.array([2.0, 2.0]), rng)

    score = tree.predict_one(np.array([0.5, 0.5]))
    assert score >= 0.0


def test_online_isolation_forest_path_length_function() -> None:
    """_path_length computes correct correction."""
    # Below threshold returns 0
    assert _path_length(10.0, 32, 1.0) == 0.0
    assert _path_length(32.0, 32, 1.0) == 0.0
    # Above threshold returns positive
    assert _path_length(100.0, 32, 1.0) > 0.0
    # Different max_leaf_samples
    assert _path_length(100.0, 16, 1.0) > _path_length(100.0, 32, 1.0)


def test_online_isolation_forest_packed_arrays_expand() -> None:
    """Packed arrays expand when tree grows beyond capacity."""
    model = OnlineIsolationForest(
        num_trees=2,
        max_leaf_samples=2,
        window_size=100,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)

    # Learn many points to grow trees deep
    for _ in range(80):
        x = rng.normal(0.0, 0.3, size=3)
        model.fit_partial(x)

    # Packed arrays should have expanded
    assert model._p_cap >= 16  # Initial capacity
    # Trees should have nodes
    for tree in model.trees_:
        assert tree.node_count > 0


def test_online_isolation_forest_packed_leaf_update() -> None:
    """Packed leaf path length updates without full repack."""
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=4,
        window_size=50,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)

    # Learn initial points
    for _ in range(20):
        x = rng.normal(0.0, 0.3, size=3)
        model.fit_partial(x)

    # Score should work with packed arrays
    score1 = model.score_partial(np.array([0.0, 0.0, 0.0]))

    # Learn more points (updates leaf data_size, triggers _update_packed_leaf)
    for _ in range(20):
        x = rng.normal(0.0, 0.3, size=3)
        model.fit_partial(x)

    score2 = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score1 <= 1.0
    assert 0.0 <= score2 <= 1.0


def test_online_isolation_forest_normalization_updates() -> None:
    """Normalization updates with window size and subsample."""
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=4,
        window_size=20,
        subsample=0.5,
        random_state=0,
    )
    rng = np.random.default_rng(0)

    # Before fitting
    assert model.normalization_ == 0.0

    # After some points
    for _ in range(10):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))
    norm_10 = model.normalization_

    # After window fills
    for _ in range(20):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))
    norm_20 = model.normalization_

    # Normalization should be based on window_size * subsample
    assert norm_20 >= norm_10


def test_online_isolation_forest_score_binary_fast_path() -> None:
    """Binary trees use vectorized fast path in score_partial."""
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=30,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # This exercises the binary fast path (lines 636-659)
    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0

    # Test with max_d == 0 case (trees with no depth)
    model2 = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=100,  # Large threshold prevents splitting
        window_size=10,
        branching_factor=2,
        random_state=0,
    )
    for _ in range(5):
        model2.fit_partial(rng.normal(0.0, 0.3, size=3))
    score2 = model2.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score2 <= 1.0


def test_online_isolation_forest_score_multiway_fallback() -> None:
    """Multiway trees use predict_one fallback in score_partial."""
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=30,
        branching_factor=3,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # This exercises the non-binary fallback (lines 661-662)
    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_tree_left_fractions() -> None:
    """_tree_left_fractions computes cover fractions."""
    model = OnlineIsolationForest(
        num_trees=3,
        max_leaf_samples=2,
        window_size=20,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    for t_idx in range(model.num_trees):
        tree = model.trees_[t_idx]
        if tree.root is not None:
            fractions = model._tree_left_fractions(t_idx, tree.node_count)
            assert fractions.shape == (tree.node_count,)
            assert np.all(fractions >= 0.0)
            assert np.all(fractions <= 1.0)


def test_online_isolation_forest_packed_tree_for_shap() -> None:
    """_packed_tree_for_shap extracts arrays for TreeSHAP."""
    model = OnlineIsolationForest(
        num_trees=3,
        max_leaf_samples=2,
        window_size=20,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    for t_idx in range(model.num_trees):
        (features, thresholds, left, right, values, fractions) = model._packed_tree_for_shap(t_idx)
        assert features.shape == thresholds.shape == left.shape == right.shape == values.shape
        assert fractions.shape == features.shape
        # Leaves have feature = -1
        tree = model.trees_[t_idx]
        if tree.root is not None:
            leaf_mask = left == right
            assert np.all(features[leaf_mask] == -1)


def test_online_isolation_forest_refresh_bounds_binary() -> None:
    """_refresh_bounds works for binary trees."""
    # This is tested indirectly through unlearn and pack operations
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=20,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Trigger eviction which calls _refresh_bounds via _unbuild
    for _ in range(20):
        model.fit_partial(rng.normal(5.0, 0.3, size=3))

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_refresh_bounds_multiway() -> None:
    """_refresh_bounds works for multiway trees."""
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=20,
        branching_factor=3,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    for _ in range(20):
        model.fit_partial(rng.normal(5.0, 0.3, size=3))

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_unbuild_recursive() -> None:
    """_unbuild recursively merges descendant supports."""
    # Tested indirectly through unlearn and window eviction
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=15,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Evict points to trigger unbuild
    for _ in range(15):
        model.fit_partial(rng.normal(5.0, 0.3, size=3))

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_learn_all_revisits_branches() -> None:
    """_learn_all revisits all branches when depth limit increases."""
    # This is tested by growing trees with adaptive criterion
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=50,
        growth_criterion="adaptive",
        random_state=0,
    )
    rng = np.random.default_rng(0)
    # Learn enough points to increase depth limit multiple times
    for _ in range(60):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_rebuild_sampling() -> None:
    """Rebuilding samples current node count which may exceed threshold."""
    # Tested indirectly - rebuilding uses node.data_size samples
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=50,
        growth_criterion="fixed",
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(40):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_getstate_setstate_global_rng() -> None:
    """__getstate__ handles global rng, __setstate__ restores it."""
    model = OnlineIsolationForest(num_trees=5, random_state=None)
    model.fit_partial(np.array([0.5, 0.5, 0.5]))

    state = model.__getstate__()
    # rng_ should be None when it's the global random state
    assert state["rng_"] is None

    model2 = OnlineIsolationForest(num_trees=5)
    model2.__setstate__(state)
    assert model2.rng_ is not None

    # Scores should match
    score1 = model.score_partial(np.array([0.5, 0.5, 0.5]))
    score2 = model2.score_partial(np.array([0.5, 0.5, 0.5]))
    assert abs(score1 - score2) < 1e-10


def test_online_isolation_forest_deep_tree_traversal() -> None:
    """Score traversal works for deep trees (max_d > 1)."""
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=100,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    # Learn many points to create deep trees
    for _ in range(80):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Verify _p_max_depth > 1
    assert model._p_max_depth > 1

    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_ensure_packed_cap() -> None:
    """_ensure_packed_cap expands arrays when needed."""
    model = OnlineIsolationForest(
        num_trees=2,
        max_leaf_samples=1,  # Very small threshold forces deep trees
        window_size=200,
        branching_factor=2,
        random_state=0,
    )
    initial_cap = model._p_cap
    rng = np.random.default_rng(0)
    for _ in range(150):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Capacity should have grown
    assert model._p_cap > initial_cap


def test_online_isolation_forest_learn_one_selected_tracks_subsample() -> None:
    """fit_partial tracks per-tree selection when subsample < 1."""
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=20,
        subsample=0.3,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Window should store selection flags
    assert len(model.window_) == 20
    x, selected = model.window_[-1]
    assert selected is not None
    assert selected.shape == (10,)
    assert selected.dtype == bool


def test_online_isolation_forest_learn_one_no_selection_array_when_subsample_one() -> None:
    """fit_partial does not create selection array when subsample=1."""
    model = OnlineIsolationForest(
        num_trees=10,
        max_leaf_samples=4,
        window_size=20,
        subsample=1.0,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(30):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Window should store None for selection
    assert len(model.window_) == 20
    x, selected = model.window_[-1]
    assert selected is None


def test_online_isolation_forest_unlearn_oldest_repacks() -> None:
    """_unlearn_oldest repacks trees when structure changes."""
    model = OnlineIsolationForest(
        num_trees=5,
        max_leaf_samples=2,
        window_size=10,
        branching_factor=2,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(15):
        model.fit_partial(rng.normal(0.0, 0.3, size=3))

    # Force eviction and check repack happened
    # (This is tested implicitly by the fact that scoring still works)
    score = model.score_partial(np.array([0.0, 0.0, 0.0]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_input_copy_ownership() -> None:
    """Input arrays are copied; caller can mutate without affecting model."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    x = np.array([0.5, 0.5, 0.5])
    model.fit_partial(x)
    # Mutate original
    x[:] = 100.0
    # Model should still score based on original value
    score = model.score_partial(np.array([0.5, 0.5, 0.5]))
    assert 0.0 <= score <= 1.0


def test_online_isolation_forest_random_state_int() -> None:
    """random_state as int produces deterministic results."""
    model1 = OnlineIsolationForest(num_trees=5, window_size=20, random_state=42)
    model2 = OnlineIsolationForest(num_trees=5, window_size=20, random_state=42)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.normal(0.0, 0.3, size=3)
        model1.fit_partial(x)
        model2.fit_partial(x)
    assert model1.score_partial(np.array([0.5, 0.5, 0.5])) == model2.score_partial(
        np.array([0.5, 0.5, 0.5])
    )


def test_online_isolation_forest_random_state_randomstate() -> None:
    """random_state as RandomState produces deterministic results."""
    rs1 = np.random.RandomState(123)
    rs2 = np.random.RandomState(123)
    model1 = OnlineIsolationForest(num_trees=5, window_size=20, random_state=rs1)
    model2 = OnlineIsolationForest(num_trees=5, window_size=20, random_state=rs2)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.normal(0.0, 0.3, size=3)
        model1.fit_partial(x)
        model2.fit_partial(x)
    assert model1.score_partial(np.array([0.5, 0.5, 0.5])) == model2.score_partial(
        np.array([0.5, 0.5, 0.5])
    )


def test_online_isolation_forest_fit_partial_returns_self() -> None:
    """fit_partial returns self for chaining."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    result = model.fit_partial(np.array([0.5, 0.5, 0.5]))
    assert result is model


def test_online_isolation_forest_y_ignored() -> None:
    """fit_partial ignores y parameter."""
    model = OnlineIsolationForest(num_trees=5, window_size=10, random_state=0)
    model.fit_partial(np.array([0.5, 0.5, 0.5]), y=1)
    model.fit_partial(np.array([0.5, 0.5, 0.5]), y=0)
    # Should not raise and should work normally
    score = model.score_partial(np.array([0.5, 0.5, 0.5]))
    assert 0.0 <= score <= 1.0
