"""Pure-Python and PyArrow-mocked tests for Arrow C Data Interface and chunked streams."""

from __future__ import annotations

import ctypes
import importlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pysad.core import _arrow
from pysad.core._arrow import (
    _ArrowArray,
    _ArrowSchema,
    iter_arrow_or_numpy_chunks,
    maybe_arrow_to_numpy,
)
from pysad.models import ExactStorm

_RELEASE_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


def _new_capsule(obj: Any, name: bytes) -> Any:
    new_cap = ctypes.pythonapi.PyCapsule_New
    new_cap.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    new_cap.restype = ctypes.py_object
    return new_cap(ctypes.addressof(obj), name, None)


class _ScalarFloat64ArrowMock:
    def __init__(self, data: np.ndarray, *, length: int | None = None, offset: int = 0) -> None:
        self._data = np.ascontiguousarray(data, dtype=np.float64)
        self._length = len(self._data) - offset if length is None else length
        self._offset = offset
        self.released: list[str] = []

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        released = self.released

        @_RELEASE_CB
        def _release_schema(_ptr: Any) -> None:
            released.append("schema")

        @_RELEASE_CB
        def _release_array(_ptr: Any) -> None:
            released.append("array")

        schema = _ArrowSchema()
        schema.format = b"d"
        schema.n_children = 0
        schema.release = _release_schema

        arr = _ArrowArray()
        arr.length = self._length
        arr.null_count = 0
        arr.offset = self._offset
        arr.n_buffers = 2
        bufs = (ctypes.c_void_p * 2)(None, self._data.ctypes.data)
        arr.buffers = bufs
        arr.release = _release_array

        self._keepalive = (schema, arr, bufs, _release_schema, _release_array)
        return _new_capsule(schema, b"arrow_schema"), _new_capsule(arr, b"arrow_array")


class _FixedListArrowMock:
    def __init__(
        self,
        data: np.ndarray,
        *,
        length: int | None = None,
        offset: int = 0,
        child_offset: int = 0,
    ) -> None:
        self._data = np.ascontiguousarray(data, dtype=np.float64)
        self._n, self._d = self._data.shape
        self._length = self._n if length is None else length
        self._offset = offset
        self._child_offset = child_offset
        self.released: list[str] = []

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        released = self.released

        @_RELEASE_CB
        def _release_schema(_ptr: Any) -> None:
            released.append("schema")

        @_RELEASE_CB
        def _release_array(_ptr: Any) -> None:
            released.append("array")

        schema = _ArrowSchema()
        schema.format = f"+w:{self._d}".encode("ascii")
        schema.n_children = 1
        schema.release = _release_schema

        child_schema = _ArrowSchema()
        child_schema.format = b"d"
        child_schema_ptr = ctypes.cast(ctypes.pointer(child_schema), ctypes.c_void_p)
        child_ptrs = (ctypes.c_void_p * 1)(child_schema_ptr)
        schema.children = child_ptrs

        child_arr = _ArrowArray()
        child_arr.length = self._n * self._d
        child_arr.null_count = 0
        child_arr.offset = self._child_offset
        child_arr.n_buffers = 2
        c_bufs = (ctypes.c_void_p * 2)(None, self._data.ctypes.data)
        child_arr.buffers = c_bufs

        parent_arr = _ArrowArray()
        parent_arr.length = self._length
        parent_arr.null_count = 0
        parent_arr.offset = self._offset
        parent_arr.n_buffers = 1
        parent_arr.n_children = 1
        parent_arr.release = _release_array
        p_bufs = (ctypes.c_void_p * 1)(None)
        parent_arr.buffers = p_bufs
        child_arr_ptr = ctypes.cast(ctypes.pointer(child_arr), ctypes.c_void_p)
        parent_children = (ctypes.c_void_p * 1)(child_arr_ptr)
        parent_arr.children = parent_children

        self._keepalive = (
            schema,
            child_schema,
            child_ptrs,
            child_arr,
            c_bufs,
            parent_arr,
            p_bufs,
            parent_children,
            _release_schema,
            _release_array,
        )
        return _new_capsule(schema, b"arrow_schema"), _new_capsule(parent_arr, b"arrow_array")


def test_maybe_arrow_to_numpy_c_interface_scalar_and_fixed_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise pure C Data Interface fallback independently of optional pyarrow.
    monkeypatch.setattr(_arrow, "_HAVE_PYARROW", False)

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert maybe_arrow_to_numpy(arr) is arr
    plain = [[1.0, 2.0]]
    assert maybe_arrow_to_numpy(plain) is plain

    data1d = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    mock1d = _ScalarFloat64ArrowMock(data1d, length=2, offset=1)
    out1d = maybe_arrow_to_numpy(mock1d)
    np.testing.assert_array_equal(out1d, np.array([20.0, 30.0]))
    assert mock1d.released == ["schema", "array"]

    empty1d = _ScalarFloat64ArrowMock(data1d, length=0, offset=0)
    out_empty1d = maybe_arrow_to_numpy(empty1d)
    assert out_empty1d.shape == (0,)
    assert empty1d.released == ["schema", "array"]

    data2d = np.arange(12.0, dtype=np.float64).reshape(4, 3)
    mock2d = _FixedListArrowMock(data2d, length=2, offset=1, child_offset=0)
    out2d = maybe_arrow_to_numpy(mock2d)
    np.testing.assert_array_equal(out2d, data2d[1:3])
    assert mock2d.released == ["schema", "array"]

    empty2d = _FixedListArrowMock(data2d, length=0)
    out_empty2d = maybe_arrow_to_numpy(empty2d)
    assert out_empty2d.shape == (0, 3)
    assert empty2d.released == ["schema", "array"]

    class _BrokenArrow:
        def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
            raise RuntimeError("broken capsule")

    broken = _BrokenArrow()
    assert maybe_arrow_to_numpy(broken) is broken


def test_maybe_arrow_to_numpy_and_chunks_with_mock_pyarrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTable:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __arrow_c_stream__(self, requested_schema: Any = None) -> None:
            return None

        def to_pandas(self) -> Any:
            arr = self._arr
            return SimpleNamespace(to_numpy=lambda copy=False: arr)

    class _FakeRecordBatch(_FakeTable):
        pass

    class _FakeArray:
        def __init__(self, values: np.ndarray, *, fixed: bool = False) -> None:
            self._values = values
            self.type = SimpleNamespace(is_fixed=fixed, list_size=values.shape[1] if fixed else 0)
            flat = values.ravel()
            self.values = SimpleNamespace(to_numpy=lambda zero_copy_only=True: flat)

        def __len__(self) -> int:
            return len(self._values)

        def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
            raise RuntimeError("handled by pa")

        def to_numpy(self, zero_copy_only: bool = False) -> np.ndarray:
            return self._values

    class _FakeStream:
        def __init__(self, batches: list[np.ndarray], *, fail: bool = False) -> None:
            self._batches = batches
            self._fail = fail

        def __arrow_c_stream__(self, requested_schema: Any = None) -> None:
            return None

    class _FakeReader:
        def __init__(self, batches: list[np.ndarray]) -> None:
            self._batches = batches

        def __iter__(self) -> Any:
            for b in self._batches:
                yield _FakeRecordBatch(b)

        def read_all(self) -> _FakeTable:
            non_empty = [b for b in self._batches if len(b)]
            stacked = np.vstack(non_empty) if non_empty else np.empty((0, 2), dtype=np.float64)
            return _FakeTable(stacked)

    def _from_stream(obj: Any) -> _FakeReader:
        if getattr(obj, "_fail", False):
            raise RuntimeError("stream failure")
        return _FakeReader(obj._batches)

    def _pa_array(obj: Any) -> _FakeArray:
        if getattr(obj, "_fail_array", False):
            raise RuntimeError("array failure")
        return obj._as_pa_array()

    fake_pa = SimpleNamespace(
        Table=_FakeTable,
        RecordBatch=_FakeRecordBatch,
        Array=_FakeArray,
        types=SimpleNamespace(
            is_fixed_size_list=lambda t: getattr(t, "is_fixed", False),
            is_float64=lambda _vt: True,
        ),
        RecordBatchReader=SimpleNamespace(from_stream=_from_stream),
        array=_pa_array,
    )
    fake_pa.types.is_fixed_size_list = lambda t: getattr(t, "is_fixed", False)
    # Give _FakeArray.type a `.value_type` attribute cleanly.

    orig_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "pyarrow":
            return fake_pa
        return orig_import(name, package)

    monkeypatch.setattr(_arrow, "_HAVE_PYARROW", True)
    monkeypatch.setattr(importlib, "import_module", _fake_import)

    x2d = np.arange(8.0, dtype=np.float64).reshape(4, 2)
    np.testing.assert_array_equal(maybe_arrow_to_numpy(_FakeTable(x2d)), x2d)
    np.testing.assert_array_equal(maybe_arrow_to_numpy(_FakeRecordBatch(x2d)), x2d)

    fa_fixed = _FakeArray(x2d, fixed=True)
    fa_fixed.type.value_type = "f64"
    np.testing.assert_array_equal(maybe_arrow_to_numpy(fa_fixed), x2d)

    fa_plain = _FakeArray(x2d, fixed=False)
    np.testing.assert_array_equal(maybe_arrow_to_numpy(fa_plain), x2d)

    stream_ok = _FakeStream([x2d[:2], np.empty((0, 2), dtype=np.float64), x2d[2:]])
    np.testing.assert_array_equal(maybe_arrow_to_numpy(stream_ok), x2d)

    chunks = list(iter_arrow_or_numpy_chunks(stream_ok))
    assert len(chunks) == 2
    np.testing.assert_array_equal(np.vstack(chunks), x2d)

    class _ArrayViaPa:
        def __init__(self, fail_array: bool = False) -> None:
            self._fail_array = fail_array
            self._fail = True

        def __arrow_c_stream__(self, requested_schema: Any = None) -> None:
            return None

        def _as_pa_array(self) -> _FakeArray:
            a = _FakeArray(x2d, fixed=True)
            a.type.value_type = "f64"
            return a

    np.testing.assert_array_equal(maybe_arrow_to_numpy(_ArrayViaPa(fail_array=False)), x2d)
    failing = _ArrayViaPa(fail_array=True)
    assert maybe_arrow_to_numpy(failing) is failing
    # Stream fallback when pyarrow RecordBatchReader.from_stream raises: falls back to maybe_arrow_to_numpy.
    chunks_fallback = list(iter_arrow_or_numpy_chunks(_ArrayViaPa(fail_array=False)))
    assert len(chunks_fallback) == 1
    np.testing.assert_array_equal(chunks_fallback[0], x2d)


def test_iter_chunks_and_fit_score_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_arrow, "_HAVE_PYARROW", False)
    arr1d = np.array([1.0, 2.0], dtype=np.float64)
    chunks_1d = list(iter_arrow_or_numpy_chunks(arr1d))
    assert len(chunks_1d) == 1 and chunks_1d[0].shape == (1, 2)

    data2d = np.arange(12.0, dtype=np.float64).reshape(4, 3)
    mock2d = _FixedListArrowMock(data2d)
    chunks_c_arr = list(iter_arrow_or_numpy_chunks(mock2d))
    assert len(chunks_c_arr) == 1
    np.testing.assert_array_equal(chunks_c_arr[0], data2d)

    mixed = iter_arrow_or_numpy_chunks([[[1.0, 2.0]], [], np.array([[3.0, 4.0]])])
    stacked = np.vstack(list(mixed))
    np.testing.assert_array_equal(stacked, np.array([[1.0, 2.0], [3.0, 4.0]]))

    X = np.random.RandomState(5).normal(size=(24, 3))
    expected = ExactStorm(window_size=10, max_radius=2.0).fit_score(X)
    streamed = np.concatenate(
        list(ExactStorm(window_size=10, max_radius=2.0).fit_score_stream([X[:10].tolist(), X[10:]]))
    )
    np.testing.assert_allclose(streamed, expected)
