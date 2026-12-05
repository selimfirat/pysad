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


def test_inqmad_adapts_past_initial_state_buffer_and_scores_outlier_higher() -> None:
    rng = np.random.RandomState(0)
    model = Inqmad(input_shape=2, dim_x=600, initial_size=10, beta=0.0, random_state=0)
    model.fit(rng.normal(scale=0.1, size=(10, 2)))
    model.fit(np.zeros((515, 2)))

    normal_score = model.score_partial(np.array([0.0, 0.0]))
    outlier_score = model.score_partial(np.array([10.0, -10.0]))
    assert outlier_score > normal_score
