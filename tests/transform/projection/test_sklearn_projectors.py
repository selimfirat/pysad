import pytest


def test_auto_components_are_sized_from_the_batch():
    import numpy as np
    from sklearn.random_projection import johnson_lindenstrauss_min_dim

    from pysad.transform.projection import GaussianRandomProjector, SparseRandomProjector

    X = np.random.RandomState(0).rand(50, 500)
    num_components = johnson_lindenstrauss_min_dim(50, eps=0.5)

    for projector_cls in [GaussianRandomProjector, SparseRandomProjector]:
        assert projector_cls(eps=0.5).fit_transform(X).shape == (50, num_components)
        assert projector_cls(eps=0.5).transform(X).shape == (50, num_components)
        assert projector_cls(eps=0.5).fit(X).transform_partial(X[0]).shape == (num_components,)

        with pytest.raises(ValueError, match="num_components='auto'"):
            projector_cls(eps=0.5).transform_partial(X[0])
        with pytest.raises(ValueError, match="num_components='auto'"):
            projector_cls(eps=0.5).fit_partial(X[0])


def test_transform_empty_batch_returns_empty_float64_array():
    import numpy as np

    from pysad.transform.projection import GaussianRandomProjector, SparseRandomProjector

    X = np.random.RandomState(0).rand(10, 8)
    empty = np.empty((0, X.shape[1]), dtype=np.float64)

    for projector_cls in [GaussianRandomProjector, SparseRandomProjector]:
        projector = projector_cls(num_components=4, random_state=0).fit(X)
        out = projector.transform(empty)
        assert out.shape == (0, 4)
        assert out.dtype == np.float64
