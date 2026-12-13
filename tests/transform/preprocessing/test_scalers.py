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


def test_instance_standard_scaler_transform_empty_batch() -> None:
    scaler = InstanceStandardScaler()
    out = scaler.transform(np.empty((0, 3)))
    assert out.shape == (0, 3)
    assert out.dtype == np.float64


def test_instance_standard_scaler_transform_mixed_constant_and_non_constant_rows() -> None:
    scaler = InstanceStandardScaler()
    X = np.array([[5.0, 5.0, 5.0], [1.0, 2.0, 3.0], [7.0, 7.0, 7.0]])
    out = scaler.transform(X)
    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [-1.224744871391589, 0.0, 1.224744871391589],
            [0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_allclose(out, expected)


def test_instance_standard_scaler_transform_non_2d_fallback() -> None:
    scaler = InstanceStandardScaler()
    X = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    out = scaler.transform(X)
    expected = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    np.testing.assert_allclose(out, expected)


def test_instance_unit_norm_scaler_transform_empty_batch() -> None:
    scaler = InstanceUnitNormScaler()
    out = scaler.transform(np.empty((0, 3)))
    assert out.shape == (0, 3)
    assert out.dtype == np.float64


def test_instance_unit_norm_scaler_transform_zero_norm_rows_returned_unchanged() -> None:
    scaler = InstanceUnitNormScaler()
    X = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    out = scaler.transform(X)
    expected = np.array([[0.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    np.testing.assert_allclose(out, expected)


def test_instance_unit_norm_scaler_transform_non_2d_fallback() -> None:
    scaler = InstanceUnitNormScaler()
    X = [[1.0, 2.0], [3.0, 4.0]]
    out = scaler.transform(X)
    expected = np.array([[0.4472135954999579, 0.8944271909999159], [0.6, 0.8]])
    np.testing.assert_allclose(out, expected)


def test_identity_scaler_transform_partial_returns_input_unchanged() -> None:
    scaler = IdentityScaler()
    X = np.array([1.0, 2.0, 3.0])
    out = scaler.transform_partial(X)
    np.testing.assert_array_equal(out, X)


def test_identity_scaler_transform_returns_float64_copy() -> None:
    scaler = IdentityScaler()
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = scaler.transform(X)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, X)
    assert out is not X


def test_identity_scaler_fit_partial_returns_self() -> None:
    scaler = IdentityScaler()
    X = np.array([1.0, 2.0, 3.0])
    result = scaler.fit_partial(X)
    assert result is scaler


def test_identity_scaler_fit_transform_returns_float64_copy() -> None:
    scaler = IdentityScaler()
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = scaler.fit_transform(X)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, X)
    assert out is not X


def test_identity_scaler_edge_cases() -> None:
    scaler = IdentityScaler()

    empty = np.empty((0, 3))
    out = scaler.transform(empty)
    assert out.shape == (0, 3)
    assert out.dtype == np.float64

    single = np.array([5.0])
    out = scaler.transform_partial(single)
    np.testing.assert_array_equal(out, single)

    constant = np.array([[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])
    out = scaler.transform(constant)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, constant)
