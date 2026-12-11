import numpy as np
import pytest


def test_generate_stream_shapes_and_labels():
    from pysad.utils import generate_stream

    X, y = generate_stream(
        num_instances=500,
        num_features=3,
        num_points=5,
        num_bursts=2,
        burst_length=10,
        num_drifts=1,
        drift_length=40,
        random_state=0,
    )

    assert X.shape == (500, 3)
    assert X.dtype == np.float64
    assert y.shape == (500,)
    assert set(np.unique(y)) == {0, 1}
    assert y.sum() == 5 + 2 * 10 + 40
    assert y[:50].sum() == 0


def test_generate_stream_random_state():
    from pysad.utils import generate_stream

    X1, y1 = generate_stream(random_state=0)
    X2, y2 = generate_stream(random_state=0)
    _, y3 = generate_stream(random_state=1)

    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(y1, y3)


def test_generate_stream_anomalies_are_far_from_normal():
    from pysad.utils import generate_stream

    X, y = generate_stream(num_drifts=0, magnitude=6.0, random_state=0)
    distances = np.linalg.norm(X, axis=1)

    assert distances[y == 1].min() > np.median(distances[y == 0])


def test_generate_stream_without_anomalies():
    from pysad.utils import generate_stream

    X, y = generate_stream(
        num_instances=200,
        num_features=3,
        num_points=0,
        num_bursts=0,
        num_drifts=0,
        random_state=0,
    )

    np.testing.assert_array_equal(X, np.random.RandomState(0).standard_normal((200, 3)))
    np.testing.assert_array_equal(y, np.zeros(200, dtype=np.int64))


def test_generate_stream_too_many_anomalies():
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="do not fit"):
        generate_stream(num_instances=100, random_state=0)


@pytest.mark.parametrize("burst_length", [0, -1, -20])
def test_generate_stream_invalid_burst_length(burst_length):
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="burst_length"):
        generate_stream(num_instances=500, num_bursts=1, burst_length=burst_length, random_state=0)


@pytest.mark.parametrize("drift_length", [0, -1, -20])
def test_generate_stream_invalid_drift_length(drift_length):
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="drift_length"):
        generate_stream(num_instances=500, num_drifts=1, drift_length=drift_length, random_state=0)


@pytest.mark.parametrize("burst_length", [0, -1])
def test_generate_stream_burst_length_ignored_without_bursts(burst_length):
    from pysad.utils import generate_stream

    X, y = generate_stream(
        num_instances=500,
        num_points=0,
        num_bursts=0,
        burst_length=burst_length,
        num_drifts=1,
        drift_length=40,
        random_state=0,
    )

    assert X.shape == (500, 2)
    assert y.sum() == 40


@pytest.mark.parametrize("drift_length", [0, -1])
def test_generate_stream_drift_length_ignored_without_drifts(drift_length):
    from pysad.utils import generate_stream

    X, y = generate_stream(
        num_instances=500,
        num_points=0,
        num_bursts=2,
        burst_length=10,
        num_drifts=0,
        drift_length=drift_length,
        random_state=0,
    )

    assert X.shape == (500, 2)
    assert y.sum() == 20


def test_generate_stream_burst_constant_offset():
    from pysad.utils import generate_stream

    num_instances = 200
    num_features = 4
    burst_length = 15
    magnitude = 5.0
    seed = 42

    X, y = generate_stream(
        num_instances=num_instances,
        num_features=num_features,
        num_points=0,
        num_bursts=1,
        burst_length=burst_length,
        num_drifts=0,
        magnitude=magnitude,
        random_state=seed,
    )
    baseline = np.random.RandomState(seed).standard_normal((num_instances, num_features))

    anomaly_idx = np.flatnonzero(y == 1)
    assert len(anomaly_idx) == burst_length
    assert np.array_equal(anomaly_idx, np.arange(anomaly_idx[0], anomaly_idx[0] + burst_length))

    offsets = X[anomaly_idx] - baseline[anomaly_idx]
    assert np.allclose(offsets, offsets[0])
    assert np.isclose(np.linalg.norm(offsets[0]), magnitude)
    np.testing.assert_array_equal(X[y == 0], baseline[y == 0])


@pytest.mark.parametrize("num_instances", [0, -1, -200])
def test_generate_stream_invalid_num_instances_value(num_instances):
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="num_instances"):
        generate_stream(num_instances=num_instances, num_points=0, num_bursts=0, num_drifts=0)


@pytest.mark.parametrize("num_instances", [True, False, 10.5, "10", None])
def test_generate_stream_invalid_num_instances_type(num_instances):
    from pysad.utils import generate_stream

    with pytest.raises(TypeError, match="num_instances"):
        generate_stream(num_instances=num_instances, num_points=0, num_bursts=0, num_drifts=0)


@pytest.mark.parametrize("num_features", [0, -1, -5])
def test_generate_stream_invalid_num_features_value(num_features):
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="num_features"):
        generate_stream(
            num_instances=10, num_features=num_features, num_points=0, num_bursts=0, num_drifts=0
        )


@pytest.mark.parametrize("num_features", [True, False, 2.5, "2", None])
def test_generate_stream_invalid_num_features_type(num_features):
    from pysad.utils import generate_stream

    with pytest.raises(TypeError, match="num_features"):
        generate_stream(
            num_instances=10, num_features=num_features, num_points=0, num_bursts=0, num_drifts=0
        )


@pytest.mark.parametrize("magnitude", [-0.1, -5.0, np.nan, np.inf, -np.inf])
def test_generate_stream_invalid_magnitude_value(magnitude):
    from pysad.utils import generate_stream

    with pytest.raises(ValueError, match="magnitude"):
        generate_stream(
            num_instances=10, magnitude=magnitude, num_points=0, num_bursts=0, num_drifts=0
        )


@pytest.mark.parametrize("magnitude", [True, False, "5.0", None])
def test_generate_stream_invalid_magnitude_type(magnitude):
    from pysad.utils import generate_stream

    with pytest.raises(TypeError, match="magnitude"):
        generate_stream(
            num_instances=10, magnitude=magnitude, num_points=0, num_bursts=0, num_drifts=0
        )


def test_generate_stream_boundary_valid_inputs():
    from pysad.utils import generate_stream

    X_min, y_min = generate_stream(
        num_instances=np.int64(1),
        num_features=np.int64(1),
        num_points=0,
        num_bursts=0,
        num_drifts=0,
        magnitude=np.float64(0.0),
        random_state=0,
    )
    assert X_min.shape == (1, 1)
    assert y_min.shape == (1,)

    seed = 7
    X_zero, y_zero = generate_stream(
        num_instances=200,
        num_features=3,
        num_points=3,
        num_bursts=1,
        burst_length=10,
        num_drifts=1,
        drift_length=20,
        magnitude=0.0,
        random_state=seed,
    )
    baseline = np.random.RandomState(seed).standard_normal((200, 3))
    np.testing.assert_allclose(X_zero, baseline)
    assert y_zero.sum() == 3 + 10 + 20
