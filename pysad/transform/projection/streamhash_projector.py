from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_transformer import BaseTransformer


def _murmurhash3_x86_32(seeds: NDArray[Any], byte_matrix: NDArray[Any]) -> NDArray[Any]:
    """Vectorized 32-bit MurmurHash3 (x86_32), matching ``mmh3.hash(s, signed=False, seed=k)``.

    Computes the hash of every row of `byte_matrix` (all of the same byte length) against every
    seed in `seeds` in one shot, instead of calling into `mmh3` once per (seed, key) pair.

    Args:
        seeds (np.uint32 array of shape (n_seeds,)): Seeds to hash with.
        byte_matrix (np.uint8 array of shape (n_keys, length)): Raw bytes of each (equal-length) key.

    Returns:
        np.uint32 array of shape (n_seeds, n_keys): Unsigned hash of each (seed, key) pair.
    """
    c1 = np.uint32(0xCC9E2D51)
    c2 = np.uint32(0x1B873593)
    n_keys, length = byte_matrix.shape
    nblocks = length // 4

    # h1 starts at the seed and is broadcast across all keys.
    h1 = np.tile(seeds.astype(np.uint32)[:, np.newaxis], (1, n_keys))

    for block in range(nblocks):
        b = byte_matrix[:, 4 * block : 4 * block + 4].astype(np.uint32)
        k1 = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)).astype(np.uint32)
        k1 = (k1 * c1).astype(np.uint32)
        k1 = ((k1 << 15) | (k1 >> 17)).astype(np.uint32)
        k1 = (k1 * c2).astype(np.uint32)
        h1 = h1 ^ k1[np.newaxis, :]
        h1 = ((h1 << 13) | (h1 >> 19)).astype(np.uint32)
        h1 = (h1 * np.uint32(5) + np.uint32(0xE6546B64)).astype(np.uint32)

    tail_size = length & 3
    if tail_size:
        tail = byte_matrix[:, nblocks * 4 : length].astype(np.uint32)
        k1 = np.zeros(n_keys, dtype=np.uint32)
        if tail_size >= 3:
            k1 = k1 ^ (tail[:, 2] << 16).astype(np.uint32)
        if tail_size >= 2:
            k1 = k1 ^ (tail[:, 1] << 8).astype(np.uint32)
        k1 = k1 ^ tail[:, 0]
        k1 = (k1 * c1).astype(np.uint32)
        k1 = ((k1 << 15) | (k1 >> 17)).astype(np.uint32)
        k1 = (k1 * c2).astype(np.uint32)
        h1 = h1 ^ k1[np.newaxis, :]

    h1 = h1 ^ np.uint32(length)
    h1 = h1 ^ (h1 >> np.uint32(16))
    h1 = (h1 * np.uint32(0x85EBCA6B)).astype(np.uint32)
    h1 = h1 ^ (h1 >> np.uint32(13))
    h1 = (h1 * np.uint32(0xC2B2AE35)).astype(np.uint32)
    h1 = h1 ^ (h1 >> np.uint32(16))

    return h1


class StreamhashProjector(BaseTransformer):
    """Projects each feature vector with the sparse StreamHash random projection of Manzoor et al. :cite:`xstream`.

    StreamHash builds each entry of the projection matrix from a hash of the feature index, so the projector accepts any number of features. The implementation is taken from the `cmuxstream-core repository <https://github.com/cmuxstream/cmuxstream-core>`_.

    Args:
        num_components (int): The number of dimensions that the target will be projected into.
        density (float): Fraction of non-zero entries in the projection matrix (Default=1/3).

    Examples:
        >>> import numpy as np
        >>> from pysad.transform.projection import StreamhashProjector
        >>> X = np.array([[0.0, 1.0, 2.0, 3.0],
        ...               [1.0, 2.0, 3.0, 4.0],
        ...               [2.0, 3.0, 4.0, 5.0],
        ...               [3.0, 4.0, 5.0, 6.0]])
        >>> projector = StreamhashProjector(num_components=2)
        >>> projector.fit_transform(X).shape
        (4, 2)
        >>> projector.fit_transform_partial(np.array([1.0, 2.0, 3.0, 4.0])).shape
        (2,)
    """

    _R: NDArray[Any] | None
    _R_ndim: int | None

    def __init__(self, num_components: int, density: float = 1 / 3.0) -> None:
        super().__init__(num_components)
        self.keys = np.arange(0, num_components, 1)
        self.constant = np.sqrt(1.0 / density) / np.sqrt(num_components)
        self.density = density
        self.n_components = num_components
        self._R = None
        self._R_ndim = None
        use_rust = (
            isinstance(num_components, int)
            and not isinstance(num_components, bool)
            and num_components >= 1
            and isinstance(density, (int, float))
            and not isinstance(density, bool)
            and density > 0
            and _kernels.should_use_rust(None, _kernels.StreamhashProjectorEngine)
        )
        self._rust_engine = (
            _kernels.StreamhashProjectorEngine(
                num_components=int(num_components), density=float(density)
            )
            if use_rust
            else None
        )

    def fit_partial(self, X: NDArray[Any]) -> StreamhashProjector:
        """Fits particular (next) timestep's features to train the projector.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            object: self.
        """
        return self

    def transform_partial(self, X: NDArray[Any]) -> NDArray[Any]:
        """Projects particular (next) timestep's vector to (possibly) lower dimensional space.

        Args:
            X (np.float64 array of shape (num_features,)): Input feature vector.

        Returns:
            np.float64 array of shape (num_components,): Projected feature vector.
        """
        if self._rust_engine is not None:
            out_rs = np.asarray(
                self._rust_engine.transform_partial(np.asarray(X, dtype=np.float64).ravel()),
                dtype=np.float64,
            )
            if not _kernels.is_verify_mode():
                return out_rs
        else:
            out_rs = None

        X_mat = X.reshape(1, -1)
        ndim = X_mat.shape[1]
        R = self._get_projection_matrix(ndim)
        out_py: NDArray[Any] = np.dot(X_mat, R.T)[0]
        if out_rs is not None:
            assert np.allclose(out_rs, out_py, atol=1e-10, rtol=1e-10, equal_nan=True)
            return out_rs
        return out_py

    def fit(self, X: NDArray[Any]) -> StreamhashProjector:
        """Returns the projector unchanged without iterating the batch."""
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Projects all instances in a 2-D batch using a single matrix product."""
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
        ):
            return np.asarray(
                self._rust_engine.transform_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        if isinstance(X, np.ndarray) and X.ndim == 2:
            if len(X) == 0:
                return np.empty((0, self.n_components), dtype=np.float64)
            R = self._get_projection_matrix(X.shape[1])
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                return np.asarray(X @ R.T, dtype=np.float64)
        return super().transform(X)

    def fit_transform(self, X: NDArray[Any]) -> NDArray[Any]:
        """Projects all instances in a 2-D batch using a single matrix product."""
        return self.transform(X)

    def _get_projection_matrix(self, ndim: int) -> NDArray[Any]:
        """Returns the projection matrix for the given number of features, building and caching it on first use.

        The matrix only depends on `ndim`, `self.keys`, `self.density` and `self.constant`, so it is
        rebuilt only when a sample with a different `ndim` than the cached one arrives.

        Args:
            ndim (int): Number of features of the incoming sample.

        Returns:
            R (np.float64 array of shape (num_components, ndim)): Projection matrix.
        """
        if self._R is None or self._R_ndim != ndim:
            self._R = self._build_projection_matrix(ndim)
            self._R_ndim = ndim

        return self._R

    def _build_projection_matrix(self, ndim: int) -> NDArray[Any]:
        """Builds the projection matrix by hashing the ASCII decimal string of every feature index.

        Feature indices are grouped by the byte length of their decimal representation (e.g. 0-9,
        10-99, ...), since MurmurHash3 processes fixed-length blocks; each group is then hashed for
        all `self.keys` seeds at once via `_murmurhash3_x86_32`, instead of hashing one entry at a
        time with `mmh3.hash`.

        Args:
            ndim (int): Number of features of the incoming sample.

        Returns:
            R (np.float64 array of shape (num_components, ndim)): Projection matrix.
        """
        seeds = self.keys.astype(np.uint32)
        density = self.density

        feature_indices = np.arange(ndim)
        feature_strings = [str(i) for i in feature_indices]
        lengths = np.array([len(s) for s in feature_strings])

        R = np.empty((self.n_components, ndim), dtype=np.float64)

        for length in np.unique(lengths):
            group = np.flatnonzero(lengths == length)
            byte_matrix = np.array(
                [[ord(c) for c in feature_strings[i]] for i in group], dtype=np.uint8
            )

            hashes = _murmurhash3_x86_32(seeds, byte_matrix)
            hash_values = hashes.astype(np.float64) / (2.0**32 - 1)

            R[:, group] = np.where(
                hash_values <= density / 2.0,
                -1 * self.constant,
                np.where(hash_values <= density, self.constant, 0.0),
            )

        return R
