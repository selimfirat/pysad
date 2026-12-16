from __future__ import annotations

from typing import ClassVar

import numpy as np
import scipy
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_model import BaseModel
from pysad.models._window import _RadiusCalibrator


class NETS(BaseModel):
    """Net-effect-based outlier detection with a cardinality grid (NETS) :cite:`yoon2019nets`, with the score of :class:`~pysad.models.ExactStorm`.

    An instance in the window of length `window_size` is a neighbor of the scored instance if their distance is not greater than `max_radius` (R). As in the paper, NETS partitions the space into hypercube cells with a diagonal of R, so the side length is R / sqrt(d) for d features, and it keeps the cardinality of each non-empty cell in the window. The cell of an instance comes from dividing each coordinate by the side length. All instances in the cell of the scored instance are its neighbors (Lemma 1), so the score counts them without distances. Its other neighbors are in the neighbor cells, whose centers are within 2R of the center of its cell (Definition 7 and Lemma 2). The score computes the distances only to the instances of these cells, as the point-level range search of the paper does.

    The paper reports an instance as an outlier if it has fewer than k neighbors. This method gives the score of :class:`~pysad.models.ExactStorm` instead: the fraction of window instances that are not neighbors of the scored instance. Thus the two models give the same scores. The cell-level bounds (Theorems 1 and 2), the conservative outer neighbor counts (Theorem 3) and the sub-dimensional filtering of Section 5 only decide the outlier status for a fixed k, so this method does not use k or these steps. It uses the full-dimensional cells, which is the choice of the paper when the sub-dimensions give no gain. In the paper, the window moves by a slide of S instances, and NETS applies the net effect of the new and the expired slide to the cell cardinalities. Here each instance gets its score when it arrives, so the slide holds one instance: the cell of the new instance gains one, and the cell of the expired instance loses one.

    Until the window is full, the fraction uses the instances that the window holds so far. An instance scored against an empty window gets the maximum score of 1. If ``max_radius`` is None, the radius comes from the first ``calibration_size`` instances, as in :class:`~pysad.models.ExactStorm`, and the cells are built again each time the radius changes. If the radius is 0, each cell holds equal instances only.

    Args:
        window_size (int): The number of instances in the window to score (Default=10000).
        max_radius (float or None): Maximum radius for the near instance selection. If None, the method sets it from the first instances (Default=None).
        calibration_size (int): The number of first instances that set the radius when ``max_radius`` is None (Default=256).
        outlier_fraction (float): The fraction of the first instances with no neighbor in the radius, when ``max_radius`` is None (Default=0.05).

    Examples:
        >>> import numpy as np
        >>> from pysad.models import NETS
        >>> rng = np.random.default_rng(0)
        >>> model = NETS(window_size=30, max_radius=1.5)
        >>> _ = model.fit_score(rng.normal(0.0, 0.2, size=(30, 3)))
        >>> model.score_partial(np.array([10.0, 10.0, 10.0])) > model.score_partial(np.zeros(3))
        True
    """

    _rust_validates_1d_f64: ClassVar[bool] = True

    def __init__(
        self,
        window_size: int = 10000,
        max_radius: float | None = None,
        calibration_size: int = 256,
        outlier_fraction: float = 0.05,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        self.window_size = window_size
        self.max_radius = max_radius
        self.calibration_size = calibration_size
        self.outlier_fraction = outlier_fraction
        self._py_radius: float | None = max_radius
        self._calibrator = _RadiusCalibrator(max_radius, calibration_size, outlier_fraction)
        self.points_: NDArray[np.float64] = np.empty(
            (0, 0)
        )  # the window as a ring buffer, (window_size, num_features)
        self.cell_: NDArray[np.int64] = np.full(
            window_size, -1
        )  # the cell of each slot, or -1 for none
        # The grid index of each cell, (window_size, num_features).
        self.cells_: NDArray[np.int64] = np.empty((0, 0), dtype=np.int64)
        self.card_: NDArray[np.int64] = np.zeros(
            window_size, dtype=np.int64
        )  # the cardinality grid, 0 is a free cell
        self._cells: dict[tuple[int, ...], int] = {}  # the cell of each non-empty grid index
        self._num = 0  # the number of instances in the window
        self._next = 0  # the slot of the next instance, which holds the oldest one in a full window
        self._rust_engine = (
            _kernels.NetsEngine(
                window_size=int(window_size),
                max_radius=None if max_radius is None else float(max_radius),
                calibration_size=int(calibration_size),
                outlier_fraction=float(outlier_fraction),
            )
            if _kernels.should_use_rust(None, _kernels.NetsEngine)
            else None
        )

    @property
    def radius_(self) -> float | None:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            r = self._rust_engine.radius
            return None if r is None else float(r)
        return self._py_radius

    @radius_.setter
    def radius_(self, value: float | None) -> None:
        self._py_radius = value

    def _sync_from_rust(self) -> None:
        if self._rust_engine is not None:
            self._py_radius = self._rust_engine.radius

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> NETS:
        """Updates the model with the next instance. The oldest instance of a full window expires.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        if self._rust_engine is not None:
            self._rust_engine.fit_partial(_kernels.as_1d_f64(X))
            if not _kernels._verify_active:
                return self
        X = np.array(X, dtype=np.float64)
        if self.points_.size == 0:
            self.points_ = np.empty((self.window_size, len(X)))
            self.cells_ = np.empty((self.window_size, len(X)), dtype=np.int64)

        i = self._next
        if self._num == self.window_size:
            self._remove(i)
        else:
            self._num += 1
        self.points_[i] = X
        self._next = (i + 1) % self.window_size

        if self._calibrator.active:
            self._py_radius = self._calibrator.update(X)
            if self._py_radius is not None:
                self._build()
        elif self._py_radius is not None:
            self._add(i)

        return self

    def _index(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """The grid index of the cell that holds each instance in X."""
        if self._py_radius is None:
            raise RuntimeError("Radius is not calibrated.")
        if self._py_radius == 0:
            # A cell with a diagonal of 0 holds equal instances only, so the bits of X index it (-0.0 + 0.0 is 0.0).
            return (X + 0.0).view(np.int64)
        cells: NDArray[np.int64] = np.floor(X / (self._py_radius / np.sqrt(X.shape[-1]))).astype(
            np.int64
        )
        return cells

    def _build(self) -> None:
        """Builds the cardinality grid of the window with the current radius."""
        cells, cell, card = np.unique(
            self._index(self.points_[: self._num]),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        self.cells_[: len(cells)] = cells
        self.card_[:] = 0
        self.card_[: len(cells)] = card
        self.cell_[: self._num] = cell.ravel()
        self._cells = {key: c for c, key in enumerate(map(tuple, cells.tolist()))}

    def _add(self, i: int) -> None:
        key = tuple(self._index(self.points_[i]).tolist())
        c = self._cells.get(key)
        if c is None:
            # A window of n instances has at most n - 1 other non-empty cells, so a free cell exists.
            c = int(np.flatnonzero(self.card_ == 0)[0])
            self._cells[key] = c
            self.cells_[c] = key
        self.card_[c] += 1
        self.cell_[i] = c

    def _remove(self, i: int) -> None:
        c = self.cell_[i]
        self.cell_[i] = -1
        if c < 0:
            return

        self.card_[c] -= 1
        if self.card_[c] == 0:
            del self._cells[tuple(self.cells_[c].tolist())]

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance as if it arrived, without adding it to the window.

        When the instance arrives, the oldest instance of a full window expires, so the instance is scored against the `window_size - 1` most recent instances. This gives the same score as `fit_score_partial`.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(_kernels.as_1d_f64(X)))
            if not _kernels._verify_active:
                return s_rs
        else:
            s_rs = None

        X = np.asarray(X, dtype=np.float64)
        expiring = self._num == self.window_size
        num_window = self._num - expiring
        if num_window == 0 or self._py_radius is None:
            s_py = 1.0
        else:
            # The oldest instance expires when X arrives.
            expired = self.cell_[self._next] if expiring else -1
            key = self._index(X)
            own = self._cells.get(tuple(key.tolist()))
            num_neighbors = 0 if own is None else self.card_[own] - (expired == own)

            # The squared distance between cell centers in side lengths, so 2R is 4 * num_features.
            active = np.flatnonzero(self.card_)
            offsets = self.cells_[active] - key  # (num_cells, num_features)
            dists = (offsets * offsets).sum(axis=1)
            near = np.zeros(self.window_size + 1, dtype=bool)  # by cell, the last entry is for -1
            near[active[(dists > 0) & (dists <= 4 * len(X))]] = True
            candidates = near[self.cell_]
            if expiring:
                candidates[self._next] = False
            num_neighbors += (
                scipy.spatial.distance.cdist(self.points_[candidates], [X]) <= self._py_radius
            ).sum()

            s_py = float(1.0 - num_neighbors / num_window)

        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"NETS verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def fit_score_partial(self, X: NDArray[np.float64], y: int | None = None) -> float:
        if self._rust_engine is not None and not _kernels._verify_active:
            return float(self._rust_engine.fit_score_partial(_kernels.as_1d_f64(X)))
        return super().fit_score_partial(X, y)

    def fit_score(
        self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None
    ) -> NDArray[np.float64]:
        if (
            self._rust_engine is not None
            and (arr := _kernels.prepare_batch_2d(self._rust_engine, X, y)) is not None
        ):
            if arr.dtype == np.float32:
                out = self._rust_engine.fit_score_batch_f32(arr)
            else:
                out = self._rust_engine.fit_score_batch(np.asarray(arr, dtype=np.float64))
            self._sync_from_rust()
            return np.asarray(out, dtype=np.float64)
        return super().fit_score(X, y)
