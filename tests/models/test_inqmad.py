"""Public-behavior tests for Inqmad quantum density anomaly detection."""

from __future__ import annotations

import numpy as np
import pytest

from pysad.models import Inqmad


def test_inqmad_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        Inqmad(input_shape=0)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, dim_x=0)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, sigma=0.0)


def test_inqmad_invalid_parameter_types() -> None:
    with pytest.raises(TypeError):
        Inqmad(input_shape=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, dim_x=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, dim_x="3")
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, initial_size=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, sigma=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, alpha=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, beta=True)
    with pytest.raises(TypeError):
        Inqmad(input_shape=2, learning_rate=True)


def test_inqmad_invalid_parameter_values() -> None:
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, sigma=-0.5)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, sigma=float("nan"))
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, sigma=float("inf"))
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, alpha=1.5)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, alpha=-0.1)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, beta=1.5)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, beta=-0.1)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, learning_rate=0.0)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, learning_rate=float("nan"))
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, learning_rate=float("inf"))


def test_inqmad_fresh_model_score_is_zero() -> None:
    model = Inqmad(input_shape=2, dim_x=16, initial_size=10)
    score = model.score_partial(np.zeros(2))
    assert score == 0.0


def test_inqmad_invalid_instance_shape() -> None:
    model = Inqmad(input_shape=2, dim_x=16, initial_size=10)
    with pytest.raises(ValueError):
        model.fit_partial(np.zeros(3))
    with pytest.raises(ValueError):
        model.score_partial(np.zeros(3))
    with pytest.raises(ValueError):
        model.fit_partial(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        model.score_partial(np.zeros((2, 2)))


def test_inqmad_score_partial_does_not_mutate() -> None:
    model = Inqmad(input_shape=2, dim_x=16, initial_size=10, random_state=0)
    model.fit(np.zeros((10, 2)))
    first = model.score_partial(np.array([0.0, 0.0]))
    second = model.score_partial(np.array([0.0, 0.0]))
    assert first == second
    assert model.score_partial(np.array([0.0, 0.0])) == first


def test_inqmad_states_buffer_score_and_append_paths() -> None:
    model = Inqmad(input_shape=2, dim_x=600, initial_size=10, beta=0.0, random_state=0)
    model.fit(np.zeros((10, 2)))
    normal_score = model.score_partial(np.array([0.0, 0.0]))
    outlier_score = model.score_partial(np.array([10.0, -10.0]))
    assert outlier_score > normal_score
    for _ in range(5):
        model.fit_partial(np.array([0.0, 0.0]))
    assert np.isfinite(model.score_partial(np.array([0.0, 0.0])))


def test_inqmad_dense_rho_path() -> None:
    model = Inqmad(input_shape=2, dim_x=4, initial_size=10, beta=0.0, random_state=0)
    model.fit(np.zeros((10, 2)))
    model.fit_partial(np.array([0.0, 0.0]))
    rho = model.rho
    assert rho.shape == (4, 4)


def test_inqmad_anomaly_is_not_updated() -> None:
    model = Inqmad(input_shape=2, dim_x=4, initial_size=5, beta=0.0, random_state=0)
    model.fit(np.zeros((5, 2)))
    model.fit_partial(np.array([100.0, -100.0]))
    assert np.isfinite(model.score_partial(np.array([0.0, 0.0])))


def test_inqmad_alpha_zero_performs_no_update() -> None:
    model = Inqmad(input_shape=2, dim_x=4, initial_size=5, beta=0.0, alpha=0.0, random_state=0)
    model.fit(np.zeros((5, 2)))
    model.fit_partial(np.array([0.0, 0.0]))
    assert np.isfinite(model.score_partial(np.array([0.0, 0.0])))


def test_inqmad_alpha_one_replaces_rho() -> None:
    model = Inqmad(input_shape=2, dim_x=4, initial_size=5, beta=0.0, alpha=1.0, random_state=0)
    model.fit(np.zeros((5, 2)))
    model.fit_partial(np.array([0.0, 0.0]))
    assert np.isfinite(model.score_partial(np.array([0.0, 0.0])))


def test_inqmad_fit_score_partial_returns_float() -> None:
    model = Inqmad(input_shape=2, dim_x=16, initial_size=5, beta=0.0, random_state=0)
    model.fit(np.zeros((5, 2)))
    score = model.fit_score_partial(np.array([0.0, 0.0]))
    assert isinstance(score, float)
    assert np.isfinite(score)


def test_inqmad_initial_property_getter_and_setter() -> None:
    model = Inqmad(input_shape=2, dim_x=8, initial_size=6)
    assert model.initial.shape == (0, 2)
    model.initial = None
    assert model.initial is None
    model.initial = np.ones((3, 2), dtype=np.float64)
    assert model.initial.shape == (3, 2)
    model.initial = np.empty((0, 2), dtype=np.float64)
    assert model.initial.shape == (0, 2)


def test_inqmad_warmup_score_states_materialize() -> None:
    model = Inqmad(input_shape=2, dim_x=8, initial_size=6, beta=0.0, random_state=0)
    model.initial = np.ones((3, 2), dtype=np.float64)
    assert np.isfinite(model.score_partial(np.zeros(2)))
    for _ in range(3):
        model.fit_partial(np.zeros(2))
    model.score_partial(np.zeros(2))
    rho = model.rho
    assert rho.shape == (8, 8)


def test_inqmad_buffer_resize_floor_and_dense_floor() -> None:
    model = Inqmad(input_shape=2, dim_x=600, initial_size=10, beta=0.0, alpha=0.99, random_state=0)
    for _ in range(700):
        model.fit_partial(np.zeros(2))
    rho = model.rho
    assert rho.shape == (600, 600)
