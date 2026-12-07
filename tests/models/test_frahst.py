import pytest


@pytest.mark.parametrize("scale", [1.0, 1e-5, 1e-6])
def test_small_units_still_raise_the_alarm(scale):
    import numpy as np

    from pysad.models import FRAHST

    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 3))
    A = rng.normal(size=(3, 4))
    X = Z[:, :2] @ A[:2] + 0.01 * rng.normal(size=(600, 4))
    X[300:] += 2.0 * Z[300:, 2:] @ A[2:]  # a third direction appears at t=300

    model = FRAHST(random_state=0)
    scores = model.fit_score(scale * X)

    assert scores[300] == 1.0
    assert model.rank_ > 1
