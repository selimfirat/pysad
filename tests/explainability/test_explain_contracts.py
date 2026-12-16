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
        if getattr(getattr(pysad.models, name), "_is_detector", False)
        and (
            hasattr(getattr(pysad.models, name), "explain_partial")
            or hasattr(getattr(pysad.models, name), "score_explain_partial")
        )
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
    elif name == "IForestASD":
        params = {"window_size": 10, "random_state": seed}
    elif name == "PCBIsolationForest":
        params = {"num_trees": 8, "window_size": 20, "stat_size": 5, "random_state": seed}
    elif name == "RSForest":
        params = {
            "window_size": 10,
            "num_trees": 5,
            "max_depth": 5,
            "node_size_limit": 2,
            "random_state": seed,
        }
    elif name == "StreamingRHF":
        params = {"window_size": 10, "num_trees": 8, "height": 4, "random_state": seed}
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
        assert exp_attr.shape == attr1.shape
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


@pytest.mark.parametrize(
    "factory",
    [
        lambda: pysad.models.RSForest(
            window_size=30, num_trees=15, max_depth=6, node_size_limit=2, random_state=0
        ),
        lambda: pysad.models.IForestASD(window_size=30, random_state=0),
        lambda: pysad.models.PCBIsolationForest(
            num_trees=20, window_size=30, stat_size=10, random_state=0
        ),
        lambda: pysad.models.StreamingRHF(window_size=30, num_trees=20, height=4, random_state=0),
    ],
    ids=["RSForest", "IForestASD", "PCBIsolationForest", "StreamingRHF"],
)
def test_tree_detectors_identify_anomalous_feature(factory) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 0.2, size=(60, 5))
    model = factory()
    model.fit(X)
    x_anom = np.zeros(5, dtype=np.float64)
    x_anom[2] = 8.0
    score, attr = model.score_explain_partial(x_anom)
    assert score == pytest.approx(model.score_partial(x_anom))
    assert int(np.argmax(attr)) == 2


def test_composite_models_explain_forwarding_and_errors() -> None:
    from pysad.transform.ensemble import MaximumScoreEnsembler
    from pysad.transform.postprocessing import ZScorePostprocessor
    from pysad.transform.preprocessing import InstanceStandardScaler

    rng = np.random.default_rng(5)
    X = rng.normal(0.0, 0.4, size=(40, 4))
    x_probe = np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float64)

    pipe = (
        InstanceStandardScaler()
        | pysad.models.LODA(num_bins=8, num_random_cuts=20, random_state=0)
        | ZScorePostprocessor(window_size=15)
    )
    pipe.fit(X)
    s_before = pipe.score_partial(x_probe)
    s_exp, attr_exp = pipe.score_explain_partial(x_probe)
    assert s_exp == pytest.approx(s_before)
    assert pipe.score_partial(x_probe) == pytest.approx(s_before)
    np.testing.assert_allclose(pipe.explain_partial(x_probe), attr_exp)

    ens = pysad.models.LODA(
        num_bins=8, num_random_cuts=20, random_state=0
    ) & pysad.models.HalfSpaceTrees(
        feature_mins=np.full(4, -3.0),
        feature_maxes=np.full(4, 3.0),
        window_size=10,
        num_trees=5,
        max_depth=4,
        random_state=0,
    )
    ens.fit(X)
    es, ea = ens.score_explain_partial(x_probe)
    assert es == pytest.approx(ens.score_partial(x_probe))
    expected_score_avg = 0.5 * (
        ens.models[0].score_explain_partial(x_probe)[1]
        + ens.models[1].score_explain_partial(x_probe)[1]
    )
    np.testing.assert_allclose(ea, expected_score_avg)
    expected_explain_avg = 0.5 * (
        ens.models[0].explain_partial(x_probe) + ens.models[1].explain_partial(x_probe)
    )
    np.testing.assert_allclose(ens.explain_partial(x_probe), expected_explain_avg)

    drift = pysad.models.DriftAdaptiveDetector(
        lambda: pysad.models.LODA(num_bins=8, num_random_cuts=20, random_state=0),
        threshold=50.0,
    )
    drift.fit(X)
    ds, da = drift.score_explain_partial(x_probe)
    assert ds == pytest.approx(drift.score_partial(x_probe))
    np.testing.assert_allclose(da, drift.model_.explain_partial(x_probe))

    bad_pipe = pysad.models.PEWMA() | ZScorePostprocessor(window_size=10)
    with pytest.raises(TypeError, match="does not support explain_partial"):
        bad_pipe.explain_partial(np.array([1.0]))

    bad_drift = pysad.models.DriftAdaptiveDetector(pysad.models.PEWMA)
    with pytest.raises(TypeError, match="does not support explain_partial"):
        bad_drift.explain_partial(np.array([1.0]))

    bad_ens_nonlin = pysad.models.ModelEnsemble(
        [pysad.models.LODA(random_state=0), pysad.models.LODA(random_state=1)],
        ensembler=MaximumScoreEnsembler(),
    )
    with pytest.raises(TypeError, match="AverageScoreEnsembler"):
        bad_ens_nonlin.explain_partial(x_probe)

    bad_ens_member = pysad.models.ModelEnsemble(
        [pysad.models.LODA(random_state=0), pysad.models.TEDA()]
    )
    with pytest.raises(TypeError, match="does not support explain_partial"):
        bad_ens_member.explain_partial(x_probe)
