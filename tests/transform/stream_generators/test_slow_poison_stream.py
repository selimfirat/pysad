import numpy as np
import pytest

from pysad.transform.stream_generators import SlowPoisonStream


def test_slow_poison_rejects_feature_mismatch():
    gen = SlowPoisonStream(random_state=0)
    gen.fit_partial(np.ones(3))
    with pytest.raises(ValueError):
        gen.transform_partial(np.ones(4))


@pytest.mark.parametrize("poison_rate", [-0.1, 1.5])
def test_slow_poison_rejects_bad_poison_rate(poison_rate: float) -> None:
    with pytest.raises(ValueError):
        SlowPoisonStream(poison_rate=poison_rate)


def test_slow_poison_rejects_bad_types() -> None:
    with pytest.raises(TypeError):
        SlowPoisonStream(poison_rate="high")
    with pytest.raises(TypeError):
        SlowPoisonStream(magnitude="high")
    with pytest.raises(TypeError):
        SlowPoisonStream(warmup="high")
    with pytest.raises(ValueError):
        SlowPoisonStream(magnitude=-1.0)
    with pytest.raises(ValueError):
        SlowPoisonStream(warmup=-1)
