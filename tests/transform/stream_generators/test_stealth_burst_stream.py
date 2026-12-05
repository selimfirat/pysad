import pytest

from pysad.transform.stream_generators import StealthBurstStream


@pytest.mark.parametrize("burst_every", [0, -1])
def test_stealth_burst_rejects_bad_burst_every(burst_every: int) -> None:
    with pytest.raises(ValueError):
        StealthBurstStream(burst_every=burst_every)


@pytest.mark.parametrize("burst_length", [0, -1])
def test_stealth_burst_rejects_bad_burst_length(burst_length: int) -> None:
    with pytest.raises(ValueError):
        StealthBurstStream(burst_length=burst_length)


def test_stealth_burst_rejects_bad_types() -> None:
    with pytest.raises(TypeError):
        StealthBurstStream(burst_every="high")
    with pytest.raises(TypeError):
        StealthBurstStream(burst_length="high")
    with pytest.raises(TypeError):
        StealthBurstStream(magnitude="high")
    with pytest.raises(ValueError):
        StealthBurstStream(magnitude=-1.0)
