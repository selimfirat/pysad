import numpy as np
import pytest

from pysad.transform.preprocessing import ShingleTransformer


@pytest.mark.parametrize(
    "size, error", [(0, ValueError), (-1, ValueError), (2.5, TypeError), (True, TypeError)]
)
def test_invalid_shingle_size_raises(size, error):
    with pytest.raises(error):
        ShingleTransformer(size)


def test_a_point_with_other_features_raises():
    transformer = ShingleTransformer(3).fit_partial(np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="features"):
        transformer.transform_partial(np.array([1.0, 2.0, 3.0]))


def test_a_point_with_non_finite_values_raises_and_is_not_fitted():
    transformer = ShingleTransformer(3)

    for bad in (np.array([1.0, np.nan]), np.array([np.inf]), np.array([1.0, -np.inf])):
        with pytest.raises(ValueError, match="non-finite"):
            transformer.transform_partial(bad)
        with pytest.raises(ValueError, match="non-finite"):
            transformer.fit_partial(bad)

    # None of the rejected points reached the history: a good point still
    # builds its shingle from copies of itself alone.
    np.testing.assert_array_equal(transformer.transform_partial(np.array([1.0])), [1, 1, 1])


def test_a_point_that_is_not_1d_raises():
    transformer = ShingleTransformer(3)

    with pytest.raises(ValueError, match="1-D"):
        transformer.transform_partial(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="1-D"):
        transformer.transform_partial(np.array([]))


def test_a_scalar_point_reads_as_one_feature():
    transformer = ShingleTransformer(2)

    np.testing.assert_array_equal(transformer.fit_transform_partial(1.0), [1.0, 1.0])


def test_a_batch_with_a_wrong_shape_raises_clearly():
    with pytest.raises(ValueError, match="1-D"):
        ShingleTransformer(2).fit_transform(np.zeros((2, 2, 2)))


def test_a_detector_scores_the_shingles_of_a_univariate_stream():
    from pysad.models import LODA

    x = np.sin(np.arange(300) * 2 * np.pi / 24)
    x[200] += 3.0  # a spike
    transformer, model = ShingleTransformer(8), LODA(random_state=0)

    scores = [model.fit_score_partial(transformer.fit_transform_partial(np.array([v]))) for v in x]

    assert np.argmax(scores[100:]) + 100 in range(200, 208)  # a shingle that holds the spike


def test_full_tells_when_a_shingle_needs_no_copies():
    transformer = ShingleTransformer(3)

    assert not transformer.full
    transformer.fit_partial(np.array([1.0]))
    assert not transformer.full
    transformer.fit_partial(np.array([2.0]))
    assert transformer.full
    assert ShingleTransformer(1).full


@pytest.mark.parametrize(
    ("shingle_size", "shape", "warm"),
    [
        (1, (12, 3), 0),
        (2, (12,), 0),
        (4, (12, 3), 1),
        (4, (1, 2), 3),
    ],
)
def test_shingle_batch_methods_match_partial_loops(shingle_size, shape, warm):
    rng = np.random.default_rng(42)
    X_warm = rng.normal(size=(warm,) if len(shape) == 1 else (warm, shape[1]))
    X = rng.normal(size=shape)

    # 1. fit_transform
    t_batch = ShingleTransformer(shingle_size)
    t_part = ShingleTransformer(shingle_size)
    if warm > 0:
        t_batch.fit(X_warm)
        for x in X_warm:
            t_part.fit_partial(x)

    np.testing.assert_array_equal(
        t_batch.fit_transform(X),
        np.array([t_part.fit_transform_partial(x) for x in X]),
    )

    # 2. transform (frozen history, including unfitted warm=0)
    X_test = rng.normal(size=shape)
    t_frozen_b = ShingleTransformer(shingle_size)
    t_frozen_p = ShingleTransformer(shingle_size)
    if warm > 0:
        t_frozen_b.fit(X_warm)
        for x in X_warm:
            t_frozen_p.fit_partial(x)
    np.testing.assert_array_equal(
        t_frozen_b.transform(X_test),
        np.array([t_frozen_p.transform_partial(x) for x in X_test]),
    )
    probe = rng.normal(size=shape[-1] if len(shape) > 1 else 1)
    np.testing.assert_array_equal(
        t_frozen_b.transform_partial(probe),
        t_frozen_p.transform_partial(probe),
    )


def _as_list(X):
    return [row for row in X]


def _as_generator(X):
    return (row for row in X)


@pytest.mark.parametrize("to_iterable", [_as_list, _as_generator], ids=["list", "generator"])
def test_iterable_fit_matches_ndarray_fit(to_iterable):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 3))
    probe = rng.normal(size=(5, 3))

    expected = ShingleTransformer(3).fit(X).transform(probe)
    actual = ShingleTransformer(3).fit(to_iterable(X)).transform(probe)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("to_iterable", [_as_list, _as_generator], ids=["list", "generator"])
def test_iterable_transform_matches_ndarray_transform(to_iterable):
    rng = np.random.default_rng(8)
    warm = rng.normal(size=(4, 3))
    X = rng.normal(size=(6, 3))

    expected = ShingleTransformer(3).fit(warm).transform(X)
    actual = ShingleTransformer(3).fit(warm).transform(to_iterable(X))

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("to_iterable", [_as_list, _as_generator], ids=["list", "generator"])
def test_iterable_fit_transform_matches_ndarray_fit_transform(to_iterable):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(6, 3))

    expected = ShingleTransformer(3).fit_transform(X)
    actual = ShingleTransformer(3).fit_transform(to_iterable(X))

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["transform", "fit_transform"])
@pytest.mark.parametrize(("shingle_size", "num_features"), [(1, 3), (2, 3), (4, 2)])
def test_an_empty_batch_returns_an_empty_float64_batch(method, shingle_size, num_features):
    out = getattr(ShingleTransformer(shingle_size), method)(np.empty((0, num_features)))

    assert out.shape == (0, shingle_size * num_features)
    assert out.dtype == np.float64


@pytest.mark.parametrize("method", ["fit", "transform", "fit_transform"])
def test_a_zero_feature_batch_raises(method):
    with pytest.raises(ValueError, match="1-D"):
        getattr(ShingleTransformer(2), method)(np.empty((3, 0)))


@pytest.mark.parametrize("method", ["fit", "transform", "fit_transform"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "neg_inf"])
def test_a_non_finite_batch_raises(method, bad):
    X = np.array([[1.0, 2.0], [bad, 3.0]])

    with pytest.raises(ValueError, match="non-finite"):
        getattr(ShingleTransformer(2), method)(X)


@pytest.mark.parametrize("method", ["fit", "transform", "fit_transform"])
def test_a_batch_with_other_features_after_fit_partial_raises(method):
    transformer = ShingleTransformer(2).fit_partial(np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="features"):
        getattr(transformer, method)(np.ones((2, 3)))
