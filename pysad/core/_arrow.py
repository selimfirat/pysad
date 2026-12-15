from __future__ import annotations

import ctypes
import importlib.util
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray


class _ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_void_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.POINTER(ctypes.c_void_p)),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("private_data", ctypes.c_void_p),
    ]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("children", ctypes.POINTER(ctypes.c_void_p)),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("private_data", ctypes.c_void_p),
    ]


_HAVE_PYARROW = importlib.util.find_spec("pyarrow") is not None


def maybe_arrow_to_numpy(X: Any) -> Any:
    """Convert Arrow C Data Interface / PyArrow objects to NumPy arrays zero-copy when possible."""
    if isinstance(X, np.ndarray):
        return X

    has_c_array = hasattr(X, "__arrow_c_array__")
    has_c_stream = hasattr(X, "__arrow_c_stream__")
    if not (has_c_array or has_c_stream):
        return X

    if _HAVE_PYARROW:
        import pyarrow as pa  # type: ignore[import-not-found, import-untyped]

        if isinstance(X, (pa.Table, pa.RecordBatch)):
            return X.to_pandas().to_numpy(copy=False)
        if isinstance(X, pa.Array):
            if pa.types.is_fixed_size_list(X.type) and pa.types.is_float64(X.type.value_type):
                flat = X.values.to_numpy(zero_copy_only=True)
                return flat.reshape(len(X), X.type.list_size)
            return X.to_numpy(zero_copy_only=False)
        try:
            reader = pa.RecordBatchReader.from_stream(X) if has_c_stream else None
            if reader is not None:
                return reader.read_all().to_pandas().to_numpy(copy=False)
        except Exception:
            pass
        try:
            arr = pa.array(X)
            if pa.types.is_fixed_size_list(arr.type) and pa.types.is_float64(arr.type.value_type):
                return arr.values.to_numpy(zero_copy_only=True).reshape(
                    len(arr), arr.type.list_size
                )
            return arr.to_numpy(zero_copy_only=False)
        except Exception:
            pass

    if has_c_array:
        try:
            schema_cap, array_cap = X.__arrow_c_array__()
            get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
            get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
            get_ptr.restype = ctypes.c_void_p

            schema_ptr = get_ptr(schema_cap, b"arrow_schema")
            array_ptr = get_ptr(array_cap, b"arrow_array")
            schema = _ArrowSchema.from_address(schema_ptr)
            array = _ArrowArray.from_address(array_ptr)
            fmt = schema.format.decode("ascii") if schema.format else ""

            try:
                if fmt == "d" and array.null_count == 0 and array.n_buffers >= 2:
                    buf_ptr = array.buffers[1]
                    length = int(array.length)
                    offset = int(array.offset)
                    if length == 0:
                        return np.empty(0, dtype=np.float64)
                    ctype_arr = (ctypes.c_double * (length + offset)).from_address(buf_ptr)
                    view = np.ctypeslib.as_array(ctype_arr)[offset : offset + length]
                    return np.array(view, dtype=np.float64, copy=True)

                if fmt.startswith("+w:") and array.null_count == 0 and array.n_children == 1:
                    width = int(fmt.split(":", 1)[1])
                    child_schema = _ArrowSchema.from_address(schema.children[0])
                    child_array = _ArrowArray.from_address(array.children[0])
                    if (
                        child_schema.format == b"d"
                        and child_array.null_count == 0
                        and child_array.n_buffers >= 2
                    ):
                        total = int(array.length) * width
                        child_off = int(child_array.offset) + int(array.offset) * width
                        if total == 0:
                            return np.empty((0, width), dtype=np.float64)
                        buf_ptr = child_array.buffers[1]
                        ctype_arr = (ctypes.c_double * (total + child_off)).from_address(buf_ptr)
                        view = np.ctypeslib.as_array(ctype_arr)[child_off : child_off + total]
                        return np.array(
                            view.reshape(int(array.length), width), dtype=np.float64, copy=True
                        )
            finally:
                if schema.release:
                    schema.release(schema_ptr)
                if array.release:
                    array.release(array_ptr)
        except Exception:
            pass

    return X


def iter_arrow_or_numpy_chunks(source: Any) -> Iterator[NDArray[Any]]:
    """Yield 2-D numeric NumPy chunks from Arrow streams, tables, Polars DataFrames, or iterables."""
    if isinstance(source, np.ndarray):
        yield np.atleast_2d(source)
        return

    if hasattr(source, "__arrow_c_stream__") and _HAVE_PYARROW:
        import pyarrow as pa  # type: ignore[import-not-found, import-untyped]

        try:
            reader = pa.RecordBatchReader.from_stream(source)
            for batch in reader:
                arr = batch.to_pandas().to_numpy(copy=False)
                if len(arr):
                    yield np.atleast_2d(arr)
            return
        except Exception:
            pass

    if hasattr(source, "__arrow_c_array__") or hasattr(source, "__arrow_c_stream__"):
        arr = maybe_arrow_to_numpy(source)
        if isinstance(arr, np.ndarray) and len(arr):
            yield np.atleast_2d(arr)
        return

    for item in source:
        arr = maybe_arrow_to_numpy(item)
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if len(arr):
            yield np.atleast_2d(arr)
