"""Tests for MCP stream data loading."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from pysad.mcp._streams import load_stream
from pysad.utils import Data, fix_seed


@pytest.mark.parametrize("max_points, expected", [(10, 200), (300, 300), (None, 1000)])
def test_synthetic_stream_size(max_points: int | None, expected: int) -> None:
    """Synthetic streams contain at least 200 points and include labels."""
    fix_seed(42)
    stream = load_stream("synthetic", max_points, None, None)

    assert stream is not None
    features, labels = stream
    assert len(features) == expected
    assert labels is not None
    assert len(labels) == expected
    assert all(row.shape == features[0].shape for row in features)


@pytest.mark.parametrize("label_column, expected_labels", [("2", [1, 0]), (None, [0, 0])])
def test_csv_stream_columns_and_limit(
    tmp_path: Path, label_column: str | None, expected_labels: list[int]
) -> None:
    """CSV loading keeps feature order, limits rows, and supplies missing labels."""
    source = tmp_path / "stream.csv"
    source.write_text("a,b,label\n1,2,1\n3,4,0\n5,6,1\n")

    stream = load_stream(str(source), 2, "1, 0", label_column)

    assert stream is not None
    features, labels = stream
    np.testing.assert_array_equal(features, [[2.0, 1.0], [4.0, 3.0]])
    assert labels == expected_labels


def test_unknown_stream() -> None:
    """Unknown stream names return no data."""
    assert load_stream("unknown", None, None, None) is None


# One representative source name from every dataset group in Data.dataset_groups().
_DATASET_GROUP_SOURCES: list[tuple[str, str]] = [
    ("odds", "cardio.mat"),
    ("nab", "nab/realKnownCause/nyc_taxi.csv"),
    ("nab-real-world", "nab/realKnownCause/nyc_taxi.csv"),
    ("ucr", "ucr/001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620.txt"),
    ("kddcup99", "kddcup99/http.csv"),
    ("smd", "smd/machine-1-1.txt"),
    ("smap", "smap/P-1.npy"),
    ("msl", "msl/M-1.npy"),
    ("creditcard", "creditcard/creditcard.arff"),
    ("insects", "insects/abrupt.csv"),
    ("tsb-drift", "tsb-drift/009_MSL_id_8_Sensor_tr_714_1st_1390.csv"),
    ("yahoo", "yahoo/real_1.csv"),
    ("swat", "swat/swat_test.csv"),
]


@pytest.mark.parametrize("group,source", _DATASET_GROUP_SOURCES)
def test_dataset_group_loads_features_and_labels(group: str, source: str) -> None:
    """Every dataset group name from Data.dataset_groups loads features and labels."""
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    labels = np.array([0, 1])
    assert source in Data.datasets(group)
    with mock.patch("pysad.mcp._streams.Data.get_data", return_value=(features, labels)) as mocked:
        stream = load_stream(source, 10, None, None)

    assert stream is not None
    stream_features, stream_labels = stream
    assert len(stream_features) == 2
    assert stream_labels == [0, 1]
    mocked.assert_called_once_with(source, download=True)
