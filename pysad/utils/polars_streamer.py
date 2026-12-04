from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from numpy.typing import NDArray

from pysad.utils._dataframe_streamer import _DataFrameStreamer

if TYPE_CHECKING:
    import polars as pl


def _iter_rows(
    data: pl.DataFrame | pl.Series,
    indices: Sequence[int] | None = None,
) -> Iterator[NDArray[Any]]:
    import polars as pl

    if isinstance(data, pl.Series):
        for row in _iter_rows(data.to_frame(), indices=indices):
            yield row[0]
        return

    # Keep null-based dtype promotion the same in every buffer.
    sample = data.head(1).with_columns(column.clear(1) for column in data if column.null_count())
    if indices is None:
        for buffer in data.iter_slices(n_rows=512):
            # NumPy conversion preserves nanoseconds that Python row values lose.
            yield from buffer.vstack(sample).to_numpy()[:-1]
    else:
        for start in range(0, len(indices), 512):
            buffer = data[list(indices[start : start + 512])]
            yield from buffer.vstack(sample).to_numpy()[:-1]


class PolarsStreamer(_DataFrameStreamer["pl.DataFrame", "pl.DataFrame | pl.Series"]):
    """Stream Polars DataFrame rows as NumPy arrays.

    Convert fixed-size row buffers in positional or shuffled order.
    Keep NumPy dtypes and timestamp precision.

    Args:
        shuffle (bool): Shuffle rows before iteration (Default=False).
        random_state (int, np.random.RandomState or None): Seed or generator for shuffling (Default=None).
            None draws from NumPy's global random state. `pysad.utils.fix_seed` seeds that state.
    """

    def _iter_rows(
        self, data: pl.DataFrame | pl.Series, indices: Sequence[int] | None = None
    ) -> Iterator[NDArray[Any]]:
        return _iter_rows(data, indices=indices)
