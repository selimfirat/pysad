"""Autodiscovered contract tests for all models exposing ``explain_partial`` or ``score_explain_partial``."""

from __future__ import annotations

import numpy as np
import pytest

import pysad.models
from pysad.utils import fix_seed
from tests.models.conftest import short_stream_params

NUM_FEATURES = 4


def _explainable_models() -> list[str]:
    return [
        name
        for name in pysad.models.__all__
        if hasattr(getattr(pysad.models, name), "explain_partial")
        or hasattr(getattr(pysad.models, name), "score_explain_partial")
    ]


EXPLAINABLE_MODELS = _explainable_models()


def _make_model(name: str, seed: int = 0):
    fix_seed(seed)
    cls = getattr(pysad.models, name)
    params = short_stream_params(name, NUM_FEATURES, seed=seed)
    if name == "HalfSpaceTrees":
        params = {
            "feature_mins": np.full(NUM_FEATURES, -5.0),
            "feature_maxes": np.full(NUM_FEATURES, 5.0),
            "window_size": 10,
            "num_trees": 5,
            "max_depth": 4,
            "random_state": seed,
        }
    elif name == "FeedbackHST":
        params = {
            "feature_mins": np.full(NUM_FEATURES, -5.0),
            "feature_maxes": np.full(NUM_FEATURES, 5.0),
            "window_size": 10,
            "num_trees": 5,
            "max_depth": 4,
            "initial_window_X": np.random.default_rng(42).normal(0.0, 0.5, size=(20, NUM_FEATURES)),
            "random_state": seed,
        }
    elif name == "KitNet":
        params = {"grace_feature_mapping": 5, "grace_anomaly_detector": 5, "random_state": seed}
    elif name == "RobustRandomCutForest":
        params = {**params, "shingle_size": 1}
    elif name == "OnlineIsolationForest":
        params = {"num_trees": 8, "max_leaf_samples": 4, "window_size": 32, "random_state": seed}
    return cls(**params)


def _explain(model, x: np.ndarray) -> tuple[float | None, np.ndarray]:
    if hasattr(model, "score_explain_partial"):
        score, attr = model.score_explain_partial(x)
        return float(score), np.asarray(attr, dtype=np.float64)
    return None, np.asarray(model.explain_partial(x), dtype=np.float64)


@pytest.mark.parametrize("name", EXPLAINABLE_MODELS, ids=EXPLAINABLE_MODELS)
def test_explain_before_fit_returns_valid_1d_array(name: str) -> None:
    model = _make_model(name)
    x = np.zeros(NUM_FEATURES, dtype=np.float64)
    score, attr = _explain(model, x)
    assert attr.ndim == 1
    assert attr.size > 0 if name == "xStream" else attr.size == NUM_FEATURES
    if score is not None:
        assert np.isfinite(score)
    if name != "LODA":
        assert np.all(np.isfinite(attr))


@pytest.mark.parametrize("name", EXPLAINABLE_MODELS, ids=EXPLAINABLE_MODELS)
def test_explain_contract_after_fit(name: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 0.5, size=(40, NUM_FEATURES))
    model = _make_model(name, seed=0)
    for xi in X:
        model.fit_partial(xi)

    x_norm = np.zeros(NUM_FEATURES, dtype=np.float64)
    x_anom = np.array([4.0, -3.0, 2.5, -2.0], dtype=np.float64)

    base_score = model.score_partial(x_anom)
    score1, attr1 = _explain(model, x_anom)
    score2, attr2 = _explain(model, x_anom)

    assert attr1.ndim == 1
    assert attr1.size > 0 if name == "xStream" else attr1.size == NUM_FEATURES
    assert np.all(np.isfinite(attr1))
    np.testing.assert_allclose(attr1, attr2)
    assert model.score_partial(x_anom) == pytest.approx(base_score)
    if score1 is not None:
        assert score1 == pytest.approx(base_score)
        assert score2 == pytest.approx(base_score)

    if hasattr(model, "explain_partial"):
        exp_attr = np.asarray(model.explain_partial(x_anom), dtype=np.float64)
        assert exp_attr.shape == (NUM_FEATURES,)
        assert np.all(np.isfinite(exp_attr))

    _, attr_norm = _explain(model, x_norm)
    if name != "FeedbackHST":
        assert not np.allclose(attr1, attr_norm)

    model_b = _make_model(name, seed=0)
    for xi in X:
        model_b.fit_partial(xi)
    _, attr_b = _explain(model_b, x_anom)
    np.testing.assert_allclose(attr1, attr_b)


@pytest.mark.parametrize("name", EXPLAINABLE_MODELS, ids=EXPLAINABLE_MODELS)
def test_explain_rejects_nan(name: str) -> None:
    model = _make_model(name)
    model.fit_partial(np.zeros(NUM_FEATURES, dtype=np.float64))
    bad = np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError):
        _explain(model, bad)


def test_loda_explanation_ranks_shifted_feature_first() -> None:
    rng = np.random.default_rng(0)
    model = pysad.models.LODA(num_bins=10, num_random_cuts=50, random_state=0)
    for x in rng.normal(0.0, 0.2, size=(200, 6)):
        model.fit_partial(x)
    anomaly = np.zeros(6, dtype=np.float64)
    anomaly[3] = 10.0
    attr = model.explain_partial(anomaly)
    assert int(np.argmax(attr)) == 3


@pytest.mark.parametrize("scale", [2.0**-20, 2.0**20])
def test_loda_explanation_does_not_depend_on_units(scale: float) -> None:
    X = np.random.default_rng(0).normal(size=(512, 3))
    # The projections on feature 0 see a single value in the window used for scoring.
    X[256:, 0] = 1.0
    x = np.array([1.0, 6.0, 0.0])
    expected = pysad.models.LODA(random_state=0).fit(X).explain_partial(x)
    t_stats = pysad.models.LODA(random_state=0).fit(scale * X).explain_partial(scale * x)

    # A power of two scales exactly, so every bin stays the same and every density scales by 1 / scale.
    np.testing.assert_allclose(t_stats, expected, rtol=1e-9)
