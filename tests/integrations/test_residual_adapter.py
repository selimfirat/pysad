"""Behavioral tests for TSFMResidualAdapter."""

from __future__ import annotations

import numpy as np
import pytest

from pysad.integrations import TSFMResidualAdapter


@pytest.mark.parametrize("window_size", [-5, 0, 1])
def test_residual_adapter_rejects_invalid_window_size(window_size: int) -> None:
    with pytest.raises(ValueError, match="window_size"):
        TSFMResidualAdapter(window_size=window_size)


@pytest.mark.parametrize("min_std", [-1.0, 0.0])
def test_residual_adapter_rejects_non_positive_min_std(min_std: float) -> None:
    with pytest.raises(ValueError, match="min_std"):
        TSFMResidualAdapter(window_size=5, min_std=min_std)


def test_residual_adapter_warmup_and_low_variance_return_zero() -> None:
    adapter = TSFMResidualAdapter(window_size=5, min_std=0.5)
    assert adapter.output_kind == "score"

    probe = np.array([1.0, 2.5, 4.0], dtype=np.float64)

    # Fewer than two fitted residuals always yields 0.0.
    score_before = adapter.transform_partial(3.0)
    assert type(score_before) is float
    assert score_before == 0.0
    np.testing.assert_array_equal(adapter.transform(probe), np.zeros(3, dtype=np.float64))

    assert adapter.fit_partial(1.0) is adapter
    assert adapter.transform_partial(3.0) == 0.0
    np.testing.assert_array_equal(adapter.transform(probe), np.zeros(3, dtype=np.float64))

    # Constant stream has zero variance, below min_std**2.
    adapter.fit_partial(1.0)
    adapter.fit_partial(1.0)
    assert adapter.transform_partial(5.0) == 0.0
    np.testing.assert_array_equal(adapter.transform(probe), np.zeros(3, dtype=np.float64))

    # Small variance below min_std**2 also yields 0.0.
    adapter.fit_partial(1.1)
    assert adapter.transform_partial(5.0) == 0.0
    out = adapter.transform(probe)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, np.zeros(3, dtype=np.float64))


def test_residual_adapter_normalizes_and_evicts_rolling_window() -> None:
    adapter = TSFMResidualAdapter(window_size=3, min_std=1e-8)
    for value in [1.0, 3.0, 5.0]:
        adapter.fit_partial(value)

    # Higher residual yields a higher normalized score, and transform_partial does not mutate state.
    low = adapter.transform_partial(1.0)
    mid = adapter.transform_partial(3.0)
    high = adapter.transform_partial(10.0)
    high_again = adapter.transform_partial(10.0)
    assert type(high) is float
    assert low < mid < high
    assert mid == pytest.approx(0.0)
    assert high == high_again

    # Pushing three new residuals evicts the original window [1.0, 3.0, 5.0].
    for value in [10.0, 20.0, 30.0]:
        adapter.fit_partial(value)

    assert adapter.transform_partial(20.0) == pytest.approx(0.0)
    assert adapter.transform_partial(30.0) > 0.0
    assert adapter.transform_partial(10.0) < 0.0


def test_residual_adapter_batch_transform_and_fit_transform_parity() -> None:
    stream = np.array([0.2, 0.5, 0.1, 0.8, 0.4, 2.5, 0.3], dtype=np.float64)

    batch_adapter = TSFMResidualAdapter(window_size=4)
    stream_adapter = TSFMResidualAdapter(window_size=4)

    batch_scores = batch_adapter.fit_transform(stream)
    stream_scores = np.array([stream_adapter.fit_transform_partial(float(x)) for x in stream])
    assert batch_scores.dtype == np.float64
    assert batch_scores.shape == stream.shape
    np.testing.assert_allclose(batch_scores, stream_scores)

    # Empty 1-D input returns an empty float64 array.
    empty = batch_adapter.transform(np.array([], dtype=np.float64))
    assert empty.dtype == np.float64
    assert empty.shape == (0,)

    # 1-D batch transform matches transform_partial without mutating statistics.
    probe = np.array([0.0, 0.5, 1.5, 4.0], dtype=np.float64)
    expected = np.array([batch_adapter.transform_partial(float(x)) for x in probe])
    transformed_1d = batch_adapter.transform(probe)
    assert transformed_1d.dtype == np.float64
    assert transformed_1d.shape == probe.shape
    np.testing.assert_allclose(transformed_1d, expected)

    # 2-D column input falls back to BasePostprocessor.transform and matches 1-D output.
    transformed_2d = batch_adapter.transform(probe.reshape(-1, 1))
    assert transformed_2d.dtype == np.float64
    assert transformed_2d.shape == (len(probe),)
    np.testing.assert_allclose(transformed_2d, expected)
