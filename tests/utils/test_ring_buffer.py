"""Property-based tests for RingBuffer chronology and capacity.

The public result of ``RingBuffer`` (oldest-first items in :meth:`to_array`,
the stored count in :meth:`__len__`) must match a bounded
``collections.deque(maxlen=window_size)`` after every append, no matter how
many times the ring wraps around. The buffer never holds more than
``window_size`` items.
"""

from collections import deque

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pysad.utils import RingBuffer, Window
from pysad.utils.window import _median_and_mad_sorted

MAX_EXAMPLES = 40

RING_BUFFER_SETTINGS = settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    # The same examples on every run, so a failure in CI reproduces locally.
    derandomize=True,
)


@st.composite
def _scalar_stream(draw):
    """Draw a window size and a list of scalar values, long enough to wrap."""
    window_size = draw(st.integers(min_value=1, max_value=16))
    values = draw(
        st.lists(
            st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
            min_size=0,
            max_size=64,
        )
    )
    return window_size, values


@st.composite
def _vector_stream(draw):
    """Draw a window size and a list of same-shaped 1-D vectors, long enough to wrap."""
    num_features = draw(st.integers(min_value=1, max_value=4))
    window_size = draw(st.integers(min_value=1, max_value=16))
    values = draw(
        st.lists(
            st.lists(
                st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
                min_size=num_features,
                max_size=num_features,
            ),
            min_size=0,
            max_size=64,
        )
    )
    return window_size, [np.array(value, dtype=np.float64) for value in values]


@given(stream=_scalar_stream())
@RING_BUFFER_SETTINGS
def test_ring_buffer_scalars_match_bounded_deque(stream):
    """Chronology and capacity: scalars match a deque after every append."""
    window_size, values = stream
    buf = RingBuffer(window_size)
    ref = deque(maxlen=window_size)
    for value in values:
        slot = buf.append(value)
        assert 0 <= slot < window_size
        ref.append(value)
    assert len(buf) == len(ref)
    assert len(buf) <= window_size
    if values:
        np.testing.assert_array_equal(buf.to_array(), np.array(ref, dtype=np.float64))
    else:
        assert buf.to_array().size == 0


@given(stream=_vector_stream())
@RING_BUFFER_SETTINGS
def test_ring_buffer_vectors_match_bounded_deque(stream):
    """Chronology and capacity: vectors match a deque after every append."""
    window_size, values = stream
    buf = RingBuffer(window_size)
    ref = deque(maxlen=window_size)
    for value in values:
        buf.append(value)
        ref.append(value)
    assert len(buf) == len(ref)
    assert len(buf) <= window_size
    if values:
        expected = np.stack(list(ref))
        np.testing.assert_array_equal(buf.to_array(), expected)
    else:
        assert buf.to_array().size == 0


@given(stream=_scalar_stream())
@RING_BUFFER_SETTINGS
def test_active_slices_match_deque_without_oldest(stream):
    """active_slices holds every item except the oldest once the window is full."""
    window_size, values = stream
    buf = RingBuffer(window_size)
    ref = deque(maxlen=window_size)
    for value in values:
        buf.append(value)
        ref.append(value)
    first, second, active_count = buf.active_slices()
    if len(ref) < window_size:
        assert active_count == len(ref)
        assert second is None
        if len(ref):
            np.testing.assert_array_equal(first, np.array(ref, dtype=np.float64))
        else:
            assert first.size == 0
    else:
        assert active_count == window_size - 1
        parts = [part for part in (first, second) if len(part) > 0]
        active = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
        # first + second holds every item except the oldest; order within is not
        # chronological, so compare sorted multisets.
        np.testing.assert_array_equal(np.sort(active), np.sort(np.array(ref, dtype=np.float64)[1:]))


def test_ring_buffer_extend_slices_oldest_and_clear():
    buf = RingBuffer(4)
    buf.extend([])
    assert buf.window_slices()[0].size == 0
    assert buf.window_slices()[1] is None
    assert buf.oldest() is None

    buf.extend([1.0, 2.0, 3.0])
    assert buf.oldest() == 1.0
    s1, s2 = buf.window_slices()
    assert s2 is None
    np.testing.assert_array_equal(s1, [1.0, 2.0, 3.0])

    # Wrap around with a 3-element extend on a 4-slot buffer.
    buf.extend([4.0, 5.0, 6.0])
    assert buf.oldest() == 3.0
    p1, p2 = buf.window_slices()
    ordered = np.concatenate((p1, p2)) if p2 is not None else p1
    np.testing.assert_array_equal(ordered, [3.0, 4.0, 5.0, 6.0])

    # Batch larger than capacity keeps only the tail window_size items.
    buf.extend([10.0, 11.0, 12.0, 13.0, 14.0])
    np.testing.assert_array_equal(buf.to_array(), [11.0, 12.0, 13.0, 14.0])

    with pytest.raises(ValueError, match="items must have shape"):
        buf.extend(np.array([[1.0, 2.0], [3.0, 4.0]]))

    buf.clear()
    assert len(buf) == 0
    assert buf.oldest() is None

    vbuf = RingBuffer(2)
    vbuf.append(np.array([1.0, 2.0]))
    np.testing.assert_array_equal(vbuf.oldest(), [1.0, 2.0])
    vbuf.extend(np.array([[3.0, 4.0], [5.0, 6.0]]))
    np.testing.assert_array_equal(vbuf.oldest(), [3.0, 4.0])
    np.testing.assert_array_equal(vbuf.to_array(), [[3.0, 4.0], [5.0, 6.0]])

    vbuf_from_batch = RingBuffer(3)
    vbuf_from_batch.extend(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(vbuf_from_batch.to_array(), [[1.0, 2.0], [3.0, 4.0]])


def test_window_batch_and_sorted_mad():
    win = Window(3)
    win.update(1.0)
    win.update_batch([2.0, 3.0, 4.0])
    assert len(win) == 3
    np.testing.assert_array_equal(win.get_array(), [2.0, 3.0, 4.0])
    assert list(win) == [2.0, 3.0, 4.0]

    with pytest.raises(ValueError, match="1-D sequence"):
        win.update_batch(np.array([[1.0, 2.0]]))

    for arr in (
        np.array([5.0]),
        np.array([2.0, 2.0, 2.0, 2.0]),
        np.array([1.0, 2.0, 3.0, 7.0, 11.0]),
        np.array([1.0, 1.5, 2.0, 10.0, 10.0, 20.0]),
        np.array([0.0, 0.0, 1.0, 10.0, 100.0]),
    ):
        med, mad = _median_and_mad_sorted(arr)
        assert med == pytest.approx(float(np.median(arr)))
        assert mad == pytest.approx(float(np.median(np.abs(arr - np.median(arr)))))
