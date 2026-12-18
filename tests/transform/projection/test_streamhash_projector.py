import warnings

import numpy as np


def _reference_projection_matrix(projector, ndim):
    """Builds the projection matrix with the original per-entry formula, independently of the cache."""
    import mmh3

    def hash_string(k, s):
        hash_value = int(mmh3.hash(s, signed=False, seed=int(k))) / (2.0**32 - 1)
        density = projector.density
        if hash_value <= density / 2.0:
            return -1 * projector.constant
        if hash_value <= density:
            return projector.constant
        return 0

    feature_names = [str(i) for i in range(ndim)]
    return np.array([[hash_string(k, f) for f in feature_names] for k in projector.keys])


def test_build_projection_matrix_matches_reference_for_various_shapes():
    """Projection matrix (via public transform(I)) equals per-entry mmh3 across digit-length groups."""
    from pysad.transform.projection import StreamhashProjector

    for num_components, ndim in [(2, 1), (50, 123), (250, 274), (3, 1234)]:
        projector = StreamhashProjector(num_components=num_components)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            actual = projector.transform(np.eye(ndim)).T

        expected = _reference_projection_matrix(projector, ndim)

        assert actual.shape == (num_components, ndim)
        assert np.array_equal(actual, expected)


def test_streamhash_projector_rebuilds_matrix_on_ndim_change():
    from pysad.transform.projection import StreamhashProjector

    num_components = 10
    rng = np.random.RandomState(61)

    projector = StreamhashProjector(num_components=num_components)

    x_narrow = rng.rand(5)
    projector.transform_partial(x_narrow)

    x_wide = rng.rand(9)
    R_ref_wide = _reference_projection_matrix(projector, 9)
    actual = projector.transform_partial(x_wide)

    assert actual.shape == (num_components,)
    assert np.allclose(actual, x_wide @ R_ref_wide.T, atol=1e-12, rtol=1e-12)


def test_streamhash_projector_partial_preserves_single_component_axis():
    from pysad.transform.projection import StreamhashProjector

    for num_features in (1, 3):
        x = np.arange(1.0, num_features + 1.0)
        expected = StreamhashProjector(num_components=1).transform(x.reshape(1, -1))[0]

        projected_t = StreamhashProjector(num_components=1).transform_partial(x)
        assert projected_t.shape == (1,)
        assert projected_t.ndim == 1
        assert np.array_equal(projected_t, expected)

        projected_ft = StreamhashProjector(num_components=1).fit_transform_partial(x)
        assert projected_ft.shape == (1,)
        assert projected_ft.ndim == 1
        assert np.array_equal(projected_ft, expected)
