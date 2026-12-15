from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels


def run_multi_stream_fit_score(
    models: Sequence[Any],
    streams: Sequence[NDArray[np.float64]],
) -> list[NDArray[np.float64]]:
    """Run ``fit_score`` across multiple ``(model, stream)`` pairs in parallel when Rust engines are active.

    Args:
        models: Sequence of PySAD detector instances.
        streams: Sequence of 2-D float64 NumPy arrays, one per model.

    Returns:
        list[np.ndarray]: Per-stream anomaly score arrays.
    """
    if len(models) != len(streams):
        raise ValueError(
            f"models length ({len(models)}) must match streams length ({len(streams)})."
        )
    if not models:
        return []

    rust_fn = _kernels.run_multi_stream_fit_score
    if rust_fn is not None and _kernels.get_backend() in ("auto", "rust"):
        engines = []
        arrays: list[NDArray[np.float64]] = []
        can_fuse = True
        for m, s in zip(models, streams, strict=True):
            eng = getattr(m, "_rust_engine", None)
            if eng is None or getattr(m, "use_rust", True) is False:
                can_fuse = False
                break
            arr = np.asarray(s, dtype=np.float64)
            if arr.ndim != 2 or not np.all(np.isfinite(arr)):
                can_fuse = False
                break
            engines.append(eng)
            arrays.append(arr)

        if can_fuse:
            outs = rust_fn(engines, arrays)
            for m in models:
                sync_fn = getattr(m, "_sync_from_rust", None)
                if sync_fn is not None:
                    sync_fn()
            return [np.asarray(o, dtype=np.float64) for o in outs]

    return [
        np.asarray(m.fit_score(s), dtype=np.float64) for m, s in zip(models, streams, strict=True)
    ]
