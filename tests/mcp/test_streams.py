"""Tests for MCP stream data loading."""

from pathlib import Path

import numpy as np
import pytest

from pysad.mcp._streams import load_stream
from pysad.utils import fix_seed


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
