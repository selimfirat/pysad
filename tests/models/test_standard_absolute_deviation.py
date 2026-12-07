import pytest


@pytest.mark.parametrize("subtracted_statistic", ["mean", "median"])
@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e6])
def test_scores_do_not_depend_on_units(subtracted_statistic, scale):
    import numpy as np

    from pysad.models import StandardAbsoluteDeviation

    X = np.random.default_rng(0).normal(size=(200, 1))
    X[150] += 5.0
    expected = StandardAbsoluteDeviation(subtracted_statistic=subtracted_statistic).fit_score(X)
    scores = StandardAbsoluteDeviation(subtracted_statistic=subtracted_statistic).fit_score(
        scale * X
    )

    # The second value is scored against one fitted value, whose standard deviation is 0.
    np.testing.assert_allclose(scores[2:], expected[2:], rtol=1e-9)
