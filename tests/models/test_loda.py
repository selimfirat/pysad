import pytest


@pytest.mark.parametrize("scale", [2.0**-20, 2.0**20])
def test_rescaling_shifts_every_score_by_the_same_amount(scale):
    import numpy as np

    from pysad.models import LODA

    X = np.random.default_rng(0).normal(size=(320, 3))
    X[128:192, 0] = 1.0  # The projections on feature 0 see a single value in this window.
    expected = LODA(window_size=64, random_state=0).fit_score(X)
    scores = LODA(window_size=64, random_state=0).fit_score(scale * X)

    # A power of two scales exactly, so every bin stays the same and each density scales by 1 / scale.
    # The first two instances are scored before any projection has a bin width.
    np.testing.assert_allclose(scores[2:] - expected[2:], np.log(scale), rtol=1e-9)
