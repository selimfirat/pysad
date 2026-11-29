from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from pysad.utils._dataframe_streamer import _DataFrameStreamer

if TYPE_CHECKING:
    import pandas as pd


def _iter_rows(data: pd.DataFrame | pd.Series) -> Iterator[NDArray[Any]]:
    dtype = data.iloc[:0].to_numpy().dtype
    if dtype.kind in "biu":
        column = data if data.ndim == 1 else data.iloc[:, 0]
        # NumPy integer and boolean columns cannot contain missing values.
        # Scan nullable columns in chunks to bound temporary memory.
        if not isinstance(column.dtype, np.dtype) and any(
            column.array[start : start + 1024].isna().any() for start in range(0, len(column), 1024)
        ):
            # Missing integers use floats. Missing booleans use objects.
            dtype = np.dtype(object if dtype.kind == "b" else np.float64)

    for start in range(0, len(data), 128):
        chunk = data.iloc[start : start + 128].to_numpy(dtype=dtype)
        for i in range(len(chunk)):
            yield chunk[i]


class PandasStreamer(_DataFrameStreamer["pd.DataFrame", "pd.DataFrame | pd.Series"]):
    """Stream DataFrame rows as NumPy arrays.

    If shuffle is False, convert rows using bounded buffers.
    Keep the row order and omit the index.

    Args:
        shuffle (bool): Whether to shuffle the data initially (Default=False).
        random_state (int, np.random.RandomState or None): Seed or random number generator for the shuffling. None draws from NumPy's global random state, which `pysad.utils.fix_seed` seeds (Default=None).
    """

    def _iter_rows(self, data: pd.DataFrame | pd.Series) -> Iterator[NDArray[Any]]:
        return _iter_rows(data)
