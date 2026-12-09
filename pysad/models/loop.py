from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.special import erf

from pysad import _kernels
from pysad.core._arrow import maybe_arrow_to_numpy
from pysad.core.base_model import BaseModel


class LocalOutlierProbability(BaseModel):
    """Scores each instance by its local outlier probability against an initial reference set :cite:`kriegel2009loop`.

    The model uses the incremental and approximate version of LoOP by Hamlet et al. :cite:`hamlet2017incremental`, as the PyNomaly library :cite:`constantinou2018pynomaly` implements it. The model fits LoOP once on ``initial_X``. Then it scores each instance with values from that fit, for example a global expected value of the probabilistic distance. The model does not learn from the stream, so ``fit_partial`` does nothing.

    Args:
        initial_X (np.float64 array of shape (num_instances, num_features)): Initial training data to calibrate the model. It must have more than ``num_neighbors`` instances.
        num_neighbors (int): The total number of neighbors to consider w.r.t. each sample (Default=10).
        extent (int): The statistical extent lambda, the number of standard deviations from the mean that the probabilistic distance covers, usually 1, 2 or 3 (Default=3).
    """

    def __init__(
        self, initial_X: NDArray[np.float64], num_neighbors: int = 10, extent: int = 3
    ) -> None:
        # Adapted from LocalOutlierProbability.fit of PyNomaly 0.4.0 (PyNomaly/loop.py,
        # https://github.com/vc1492a/PyNomaly) for a single cluster. For licensing information,
        # see the end of this file.
        self.initial_X = np.asarray(initial_X, dtype=np.float64)
        self.num_neighbors = num_neighbors
        self.extent = extent

        distances = cdist(self.initial_X, self.initial_X)
        np.fill_diagonal(distances, np.inf)
        neighbors = np.argpartition(distances, num_neighbors, axis=1)[:, :num_neighbors]
        neighbor_distances = np.take_along_axis(distances, neighbors, axis=1)
        prob_distances = extent * np.sqrt((neighbor_distances**2).sum(axis=1) / num_neighbors)
        prob_distances_ev = prob_distances[neighbors].mean(axis=1)
        plofs = np.asarray(self._prob_outlier_factor(prob_distances, prob_distances_ev))
        self.prob_distance_ev_ = prob_distances_ev.mean()
        self.norm_prob_outlier_factor_ = extent * np.sqrt((plofs**2).sum() / plofs.size)
        self._rust_engine = (
            _kernels.LoopEngine(self.initial_X, num_neighbors=int(num_neighbors), extent=float(extent))
            if _kernels.should_use_rust(None, _kernels.LoopEngine)
            else None
        )

    @staticmethod
    def _prob_outlier_factor(
        prob_distance: NDArray[np.float64] | float, prob_distance_ev: NDArray[np.float64] | float
    ) -> NDArray[np.float64] | float:
        if np.all(prob_distance == prob_distance_ev):
            return np.zeros(np.shape(prob_distance))
        prob_distance_ev = np.where(prob_distance_ev == 0.0, 1.0e-8, prob_distance_ev)
        return prob_distance / prob_distance_ev - 1.0

    def fit_partial(self, X: NDArray[np.float64], y: int | None = None) -> LocalOutlierProbability:
        """Updates the model with the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to fit.
            y (int): Ignored since the model is unsupervised (Default=None).

        Returns:
            object: self.
        """
        return self

    def score_partial(self, X: NDArray[np.float64]) -> float:
        """Scores the anomalousness of the next instance.

        Args:
            X (np.float64 array of shape (num_features,)): The instance to score. Higher scores represent more anomalous instances whereas lower scores correspond to more normal instances.

        Returns:
            float: The anomalousness score of the input instance.
        """
        if self._rust_engine is not None:
            s_rs = float(self._rust_engine.score_partial(np.asarray(X, dtype=np.float64).ravel()))
            if not _kernels.is_verify_mode():
                return s_rs
        else:
            s_rs = None

        neighbor_distances = np.full(self.num_neighbors, 9e10)
        for instance in self.initial_X:
            diff = instance - X
            distance = np.dot(diff, diff) ** 0.5
            largest = neighbor_distances.argmax()
            if distance < neighbor_distances[largest]:
                neighbor_distances[largest] = distance
        ssd = (neighbor_distances**2).sum()
        prob_distance = self.extent * np.sqrt(ssd / self.num_neighbors)
        plof = self._prob_outlier_factor(prob_distance, self.prob_distance_ev_)
        if plof == self.norm_prob_outlier_factor_:
            s_py = 0.0
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                s_py = float(
                    np.maximum(0.0, erf(plof / (self.norm_prob_outlier_factor_ * np.sqrt(2.0))))
                )
        if s_rs is not None:
            assert abs(s_rs - s_py) <= 1e-10, f"LoOP verify mismatch: {s_rs} vs {s_py}"
            return s_rs
        return s_py

    def score(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            return np.asarray(
                self._rust_engine.score_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().score(X)

    def fit_score(self, X: NDArray[np.float64], y: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        X = maybe_arrow_to_numpy(X)
        if y is not None and len(X) != len(y):
            raise ValueError("X and y must have the same length.")
        if (
            self._rust_engine is not None
            and not _kernels.is_verify_mode()
            and isinstance(X, np.ndarray)
            and X.ndim == 2
            and X.dtype.kind in "fiu"
            and not np.isnan(X).any()
        ):
            return np.asarray(
                self._rust_engine.fit_score_batch(np.asarray(X, dtype=np.float64)),
                dtype=np.float64,
            )
        return super().fit_score(X, y)


# The fit and score code above is adapted from PyNomaly 0.4.0 and rewritten in vectorized
# NumPy. PyNomaly is distributed under the following license:
#
# Copyright 2017 Valentino Constantinou.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
