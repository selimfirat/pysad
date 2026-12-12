"""Load feature vectors and labels for MCP sessions."""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from pysad.utils import ArrayStreamer, CSVStreamer, Data, generate_stream

# Every built-in dataset name that Data.get_data can load, across all dataset groups.
_DATASET_NAMES = frozenset(name for group in Data.dataset_groups() for name in Data.datasets(group))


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

    Dataset sources are the file names returned by ``Data.datasets()`` for every
    dataset group, for example ``"odds/cardio.mat"``,
    ``"nab/realKnownCause/nyc_taxi.csv"``, ``"smd/machine-1-1.txt"``, or
    ``"yahoo/real_1.csv"``. They are loaded through ``Data.get_data``. Local CSV
    file paths still end with ``.csv`` and are read with :func:`_load_csv`.

    Args:
        source: Built-in dataset name, "synthetic", or CSV file path.
        max_points: Point limit. Synthetic streams contain at least 200 points.
        feature_columns: Comma-separated CSV column indices, or None for all features.
            Only used for local CSV files.
        label_column: CSV label column index, or None for no label column.
            Only used for local CSV files.

    Returns:
        Feature vectors and labels, or None for an unknown source.
    """
    if source in _DATASET_NAMES:
        X, y = Data().get_data(source, download=True)
        if max_points:
            X = X[:max_points]
            y = y[:max_points] if y is not None else None
    elif source == "synthetic":
        X, y = generate_stream(num_instances=max(max_points or 1000, 200))
    elif source.endswith(".csv"):
        return _load_csv(source, max_points, feature_columns, label_column)
    else:
        return None
    return list(ArrayStreamer().iter(X)), y.tolist() if y is not None else None
