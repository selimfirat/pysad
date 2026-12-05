"""Consolidated numerical tests for streaming scalers in ``pysad.transform.preprocessing``."""

from __future__ import annotations

import numpy as np

from pysad.transform.preprocessing import (
    MinMaxScaler,
    StandardScaler,
)


def test_min_max_and_standard_scalers_match_batch_and_window() -> None:
    X = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0], [6.0, 40.0]])

    mm = MinMaxScaler()
    mm.fit(X)
    np.testing.assert_allclose(mm.transform_partial(np.array([3.0, 25.0])), [0.5, 0.5])

    ss = StandardScaler()
    ss.fit(X)
    probe = np.array([5.0, 35.0])
    expected = (probe - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    np.testing.assert_allclose(ss.transform_partial(probe), expected)
