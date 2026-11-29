from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator
from typing import Any, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from pysad.core.base_streamer import BaseStreamer
from pysad.utils.array_streamer import ArrayStreamer

_FrameT = TypeVar("_FrameT")
_LabelT = TypeVar("_LabelT")


class _DataFrameStreamer(BaseStreamer[_FrameT, _LabelT]):
    """Shared streaming implementation for DataFrame/Series containers."""

    def __init__(
        self, shuffle: bool = False, random_state: int | np.random.RandomState | None = None
    ) -> None:
        super().__init__(shuffle=shuffle)
        self.array_iterator = ArrayStreamer(shuffle=shuffle, random_state=random_state)

    @abstractmethod
    def _iter_rows(self, data: Any) -> Iterator[NDArray[Any]]:
        """Yield rows of a DataFrame or Series in order using bounded buffers."""

    @overload
    def iter(self, X: _FrameT, y: None = None) -> Iterator[NDArray[Any]]: ...

    @overload
    def iter(self, X: _FrameT, y: _LabelT) -> Iterator[tuple[NDArray[Any], Any]]: ...

    def iter(
        self, X: _FrameT, y: _LabelT | None = None
    ) -> Iterator[NDArray[Any] | tuple[NDArray[Any], Any]]:
        """Yield feature rows and optional labels in positional order.

        If shuffle is True, yield the rows in shuffled order.
        Series labels give scalars. DataFrame labels give one-dimensional arrays.

        Args:
            X: Feature rows in the container that the streamer supports.
            y: Labels in the same row order, or None (Default=None).
        """
        x_any: Any = X
        y_any: Any = y
        if y_any is not None and len(x_any) != len(y_any):
            raise ValueError("X and y must have the same length.")

        if not self.shuffle:
            if y_any is None:
                yield from self._iter_rows(x_any)
            else:
                yield from zip(self._iter_rows(x_any), self._iter_rows(y_any), strict=True)
            return

        if y_any is None:
            yield from self.array_iterator.iter(x_any.to_numpy())
        else:
            yield from self.array_iterator.iter(x_any.to_numpy(), y_any.to_numpy())
