"""Load feature vectors and labels for MCP sessions."""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from pysad.utils import ArrayStreamer, CSVStreamer, Data, generate_stream

_BUNDLED_SOURCES = {
    "nyc_taxi": ("nab/realKnownCause/nyc_taxi.csv", True),
    "arrhythmia": ("arrhythmia.mat", False),
    "creditcard": ("creditcard/creditcard.arff", False),
}


def _load_csv(
    source: str,
    max_points: int | None,
    feature_columns: str | None,
    label_column: str | None,
) -> tuple[list[NDArray[Any]], list[int]]:
    """Read CSV rows and use zero labels when the CSV has no label column."""
    streamer = CSVStreamer(
        feature_columns=[int(c.strip()) for c in feature_columns.split(",")]
        if feature_columns
        else None,
        label_column=int(label_column) if label_column else None,
        has_header=True,
    )
    features: list[NDArray[Any]] = []
    labels: list[int] = []
    for item in streamer.iter(source):
        if max_points and len(features) >= max_points:
            break
        x, label = item if isinstance(item, tuple) else (item, None)
        features.append(x)
        labels.append(int(label) if label is not None else 0)
    return features, labels


def load_stream(
    source: str,
    max_points: int | None,
    feature_columns: str | None,
    label_column: str | None,
) -> tuple[list[NDArray[Any]], list[int] | None] | None:
    """Load a named stream or CSV file. Return None for an unknown source.

    Args:
        source: Built-in source name or CSV path.
        max_points: Point limit. Synthetic streams contain at least 200 points.
        feature_columns: Comma-separated CSV column indices, or None for all features.
        label_column: CSV label column index, or None for no label column.

    Returns:
        Feature vectors and labels, or None for an unknown source.
    """
    if source.endswith(".csv"):
        return _load_csv(source, max_points, feature_columns, label_column)
    if source == "synthetic":
        X, y = generate_stream(num_instances=max(max_points or 1000, 200))
    elif source in _BUNDLED_SOURCES:
        path, drop_first = _BUNDLED_SOURCES[source]
        X, y = Data().get_data(path, download=True)
        if drop_first:
            X = X[:, 1:]
        if max_points:
            X = X[:max_points]
            y = y[:max_points] if y is not None else None
    else:
        return None
    return list(ArrayStreamer().iter(X)), y.tolist() if y is not None else None
