from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar

from numpy.typing import NDArray

_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")


def _update_meter_pair(
    first: Sequence[Any],
    second: Sequence[Any],
    X: NDArray[Any],
) -> None:
    """Update two per-feature meter sequences in lockstep for one instance."""
    for meter_a, meter_b, x in zip(first, second, X, strict=True):
        value = float(x)
        meter_a.update(value)
        meter_b.update(value)


def _require_meter_pair(
    first: list[_T1] | None,
    second: list[_T2] | None,
    scaler_name: str,
) -> tuple[list[_T1], list[_T2]]:
    """Return initialized meter lists or raise a consistent initialization error."""
    if first is None or second is None:
        raise RuntimeError(f"{scaler_name} meters failed to initialize.")
    return first, second
