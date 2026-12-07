import pytest


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e6])
def test_scores_do_not_depend_on_units(scale):
    import numpy as np

    from pysad.models import xStream

    X = np.random.default_rng(0).normal(size=(200, 3))
    X[150] += 5.0
    expected = xStream(window_size=50, random_state=0).fit_score(X)
    scores = xStream(window_size=50, random_state=0).fit_score(scale * X)

    # The first window is binned with a fixed width of 0.5 until the bin widths are estimated from it.
    np.testing.assert_array_equal(scores[50:], expected[50:])
