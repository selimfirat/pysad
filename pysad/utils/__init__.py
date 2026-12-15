"""
The :mod:`pysad.utils` module includes utility functions used in the `PySAD` framework, which can also be useful for streaming learning.
"""

import random

import numpy as np
from numpy.typing import NDArray

from .array_streamer import ArrayStreamer
from .array_streamer import _iterate as _iterate
from .count_min_sketch import CountMinSketch
from .csv_streamer import CSVStreamer
from .data import Data
from .hyperloglog import HyperLogLog
from .pandas_streamer import PandasStreamer
from .parallel import run_multi_stream_fit_score
from .plotting import plot_stream, plot_streaming_ribbon
from .polars_streamer import PolarsStreamer
from .synthetic import generate_stream
from .validation import check_feature_bounds, check_univariate
from .window import RingBuffer, Window

__all__ = [
    "ArrayStreamer",
    "check_feature_bounds",
    "check_univariate",
    "CountMinSketch",
    "CSVStreamer",
    "Data",
    "fix_seed",
    "generate_stream",
    "get_minmax_array",
    "get_minmax_scalar",
    "HyperLogLog",
    "PandasStreamer",
    "plot_stream",
    "plot_streaming_ribbon",
    "PolarsStreamer",
    "RingBuffer",
    "run_multi_stream_fit_score",
    "Window",
]


def fix_seed(seed: int) -> None:
    """Seed Python's ``random`` module and NumPy's global random state.

    Components with ``random_state=None`` draw from NumPy's global state.

    Args:
        seed (int): Seed used to reproduce random draws.

    Examples:
        >>> import numpy as np
        >>> from pysad.utils import fix_seed
        >>> fix_seed(0)
        >>> round(float(np.random.random()), 4)
        0.5488
    """
    random.seed(seed)
    np.random.seed(seed)


def get_minmax_array(X: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the minimum and maximum of each feature across input instances.

    The returned arrays can be passed as ``feature_mins`` and ``feature_maxes``
    to ``HalfSpaceTrees`` and ``RSHash``.

    Args:
        X (np.float64 array of shape (num_instances, num_features)): The input array.

    Returns:
        tuple[np.ndarray, np.ndarray]: The minimum and the maximum of each feature, each a np.float64 array of shape (num_features,).

    Examples:
        >>> import numpy as np
        >>> from pysad.utils import get_minmax_array
        >>> X = np.array([[1.0, 5.0], [3.0, 2.0], [0.0, 8.0]])
        >>> mins, maxes = get_minmax_array(X)
        >>> mins.tolist()
        [0.0, 2.0]
        >>> maxes.tolist()
        [3.0, 8.0]
    """
    return np.min(X, axis=0), np.max(X, axis=0)


def get_minmax_scalar(x: NDArray[np.float64]) -> tuple[float, float]:
    """Return the minimum and maximum across all elements as Python floats.

    Args:
        x (np.float64 array of any shape): Input array.

    Returns:
        tuple[float, float]: The minimum and the maximum value in the array.
    """
    return float(x.min()), float(x.max())
