"""Public-behavior tests for Inqmad quantum density anomaly detection."""

from __future__ import annotations

import numpy as np
import pytest

from pysad.models import Inqmad


def test_inqmad_adapts_and_scores_outliers_higher() -> None:
    rng = np.random.default_rng(0)
    model = Inqmad(input_shape=3, dim_x=32, initial_size=20, sigma=1.0, random_state=0)
    for x in rng.normal(0.0, 0.3, size=(80, 3)):
        model.fit_partial(x)

    assert model.score_partial(np.array([5.0, 5.0, 5.0])) > model.score_partial(np.zeros(3))


def test_inqmad_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        Inqmad(input_shape=0)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, dim_x=0)
    with pytest.raises(ValueError):
        Inqmad(input_shape=2, sigma=0.0)
