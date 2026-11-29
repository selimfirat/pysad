"""Consolidated numerical tests for streaming scalers in ``pysad.transform.preprocessing``."""

from __future__ import annotations

import numpy as np

from pysad.transform.preprocessing import (
    IdentityScaler,
    InstanceStandardScaler,
    InstanceUnitNormScaler,
    MinMaxScaler,
    StandardScaler,
)


def test_identity_scaler_preserves_input() -> None:
    x = np.array([1.0, -2.5, 4.0])
    np.testing.assert_array_equal(IdentityScaler().fit_transform_partial(x), x)


def test_instance_standard_and_unit_norm_scalers() -> None:
    x = np.array([2.0, 4.0, 6.0])
    z = InstanceStandardScaler().fit_transform_partial(x)
    np.testing.assert_allclose(z.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(z.std(), 1.0, atol=1e-12)

    u = InstanceUnitNormScaler().fit_transform_partial(np.array([3.0, 4.0]))
    np.testing.assert_allclose(u, np.array([0.6, 0.8]))
    np.testing.assert_allclose(
        InstanceUnitNormScaler().fit_transform_partial(np.zeros(3)), np.zeros(3)
    )


def test_min_max_and_standard_scalers_match_batch_and_window() -> None:
    X = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0], [6.0, 40.0]])

    mm = MinMaxScaler()
    mm.fit(X)
    np.testing.assert_allclose(mm.transform_partial(np.array([3.0, 25.0])), [0.5, 0.5])

    ss = StandardScaler()
    ss.fit(X)
    expected = (np.array([3.0, 25.0]) - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    np.testing.assert_allclose(ss.transform_partial(np.array([3.0, 25.0])), expected, rtol=0.15)

    out = StandardScaler().fit_transform(X)
    assert out.shape == X.shape and np.all(np.isfinite(out))
