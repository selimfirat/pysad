from __future__ import annotations

from abc import ABCMeta, abstractmethod
from collections.abc import Iterable
from math import sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from pysad import _kernels
from pysad.core.base_metric import BaseMetric

_BINARY_LABEL_ERROR = "y_true must be 0 or 1."
_LENGTH_MISMATCH_ERROR = "y_true and y_pred must have the same length."
_AUROC_CLASS_ERROR = "Only one class present in y_true. ROC AUC score is not defined in that case."

__bibtex__ = r"""
@article{dawid1984prequential,
  author={Dawid, A. P.},
  title={Present Position and Potential Developments: Some Personal Views:
         Statistical Theory: The Prequential Approach},
  journal={Journal of the Royal Statistical Society. Series A (General)},
  volume={147},
  number={2},
  pages={278--292},
  year={1984},
  doi={10.2307/2981683}
}
"""


def _validate_binary_probability(y_true: int, y_pred: float) -> None:
    """Require a binary label and a finite anomaly probability in [0, 1]."""
    if y_true not in (0, 1):
        raise ValueError(_BINARY_LABEL_ERROR)
    if not 0.0 <= y_pred <= 1.0:
        raise ValueError("y_pred must be a finite probability in [0, 1].")


def _binary_probability_batch(
    y_true: Iterable[int],
    y_pred: Iterable[float],
    probability_error: str = "y_pred must be a finite probability in [0, 1].",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validates a whole batch of binary labels and probabilities, returning float arrays."""
    yt_arr = y_true if isinstance(y_true, np.ndarray) else np.asarray(list(y_true))
    yp_arr = y_pred if isinstance(y_pred, np.ndarray) else np.asarray(list(y_pred))
    if len(yt_arr) != len(yp_arr):
        raise ValueError(_LENGTH_MISMATCH_ERROR)
    if not ((yt_arr == 0) | (yt_arr == 1)).all():
        raise ValueError(_BINARY_LABEL_ERROR)
    yp_arr = yp_arr.astype(np.float64, copy=False)
    if not ((yp_arr >= 0.0) & (yp_arr <= 1.0)).all():
        raise ValueError(probability_error)
    return yt_arr.astype(np.float64, copy=False), yp_arr


def _confusion_counts_batch(
    y_true: Iterable[int],
    y_pred: Iterable[float],
    threshold: float | None,
) -> tuple[int, int, int, int]:
    """Validates binary inputs and returns ``(tp, fp, fn, tn)``."""
    yt_arr = y_true if isinstance(y_true, np.ndarray) else np.asarray(list(y_true))
    yp_arr = y_pred if isinstance(y_pred, np.ndarray) else np.asarray(list(y_pred))
    if len(yt_arr) != len(yp_arr):
        raise ValueError(_LENGTH_MISMATCH_ERROR)
    if len(yt_arr) == 0:
        return (0, 0, 0, 0)

    yt_valid = (yt_arr == 0) | (yt_arr == 1)
    if threshold is None:
        yp_valid = (yp_arr == 0) | (yp_arr == 1)
        if not yt_valid.all():
            raise ValueError(_BINARY_LABEL_ERROR)
        if not yp_valid.all():
            raise ValueError("y_pred must be 0 or 1 when threshold is None.")
        pred_pos = yp_arr == 1
    else:
        if not yt_valid.all():
            raise ValueError(_BINARY_LABEL_ERROR)
        pred_pos = yp_arr >= threshold

    actual_pos = yt_arr == 1
    n_pos = int(actual_pos.sum())
    n_pred = int(pred_pos.sum())
    tp = int((actual_pos & pred_pos).sum())
    fp = n_pred - tp
    fn = n_pos - tp
    tn = len(yt_arr) - n_pos - fp
    return (tp, fp, fn, tn)


class BaseSKLearnMetric(BaseMetric, metaclass=ABCMeta):
    """Abstract base class for ranking metrics that require full score history."""

    def __init__(self) -> None:
        self.y_true: list[int] = []
        self.y_pred: list[float] = []

    def update(self, y_true: int, y_pred: float) -> None:
        """Updates the metric with given true and predicted value for a timestep.

        Args:
            y_true (int): Ground truth class. Either 1 or 0.
            y_pred (float): Predicted class or anomaly score. Higher values correspond to more anomalousness and lower values correspond to more normalness.

        Raises:
            ValueError: If ``y_true`` is not ``0`` or ``1``.
        """
        if y_true not in (0, 1):
            raise ValueError(_BINARY_LABEL_ERROR)
        self.y_true.append(y_true)
        self.y_pred.append(y_pred)

    def update_batch(self, y_true: Iterable[int], y_pred: Iterable[float]) -> BaseSKLearnMetric:
        """Appends batches of true labels and predicted values in stream order.

        Raises:
            ValueError: If ``y_true`` and ``y_pred`` differ in length or ``y_true`` contains values other than ``0`` or ``1``.
        """
        yt_list = y_true.tolist() if isinstance(y_true, np.ndarray) else list(y_true)
        yp_list = y_pred.tolist() if isinstance(y_pred, np.ndarray) else list(y_pred)
        if len(yt_list) != len(yp_list):
            raise ValueError(_LENGTH_MISMATCH_ERROR)
        if any(yt not in (0, 1) for yt in yt_list):
            raise ValueError(_BINARY_LABEL_ERROR)
        self.y_true.extend(yt_list)
        self.y_pred.extend(yp_list)
        return self

    def get(self) -> float:
        """Gets the current value of the score.

        Returns:
            float: The current score.
        """
        return self._evaluate(self.y_true, self.y_pred)

    def has_both_classes(self) -> bool:
        """Checks if both classes (0 and 1) have been observed in the recorded labels.

        Returns:
            bool: True if both classes are present, False otherwise.
        """
        return len(set(self.y_true)) > 1

    @abstractmethod
    def _evaluate(self, y_true: list[int], y_pred: list[float]) -> float:
        """Abstract method to be filled with the sklearn metric.

        Args:
            y_true (list[int]): Ground truth classes.
            y_pred (list[float]): Predicted classes or scores.
        """
        pass


class BrierScoreMetric(BaseMetric):
    """Mean squared error for binary anomaly probabilities.

    Labels use 1 for anomalies and 0 for normal instances. Predictions give
    the probability of an anomaly, from 0 to 1. Lower scores mean better
    predictions. The score ranges from 0 for perfect predictions to 1 for
    fully wrong predictions. An empty stream returns 0.0.

    Each update takes constant time. A running squared-error sum and count
    keep memory use constant as the stream grows.
    """

    def __init__(self) -> None:
        super().__init__()
        self.squared_error_sum_ = 0.0
        self.count_ = 0
        self.positives_ = 0
        self.negatives_ = 0

    def update(self, y_true: int, y_pred: float) -> None:
        """Record one binary label and anomaly probability.

        Args:
            y_true (int): True label, 1 for an anomaly or 0 for normal.
            y_pred (float): Probability of an anomaly in [0, 1].

        Raises:
            ValueError: If the label is not 0 or 1, or the probability
                is not finite or lies outside [0, 1]. Invalid pairs leave
                the metric unchanged.
        """
        _validate_binary_probability(y_true, y_pred)
        error = float(y_pred) - float(y_true)
        self.squared_error_sum_ += error * error
        self.count_ += 1
        if y_true == 1:
            self.positives_ += 1
        else:
            self.negatives_ += 1

    def update_batch(self, y_true: Iterable[int], y_pred: Iterable[float]) -> BrierScoreMetric:
        """Record batches of binary labels and anomaly probabilities in vectorized form.

        Args:
            y_true (Iterable[int]): True labels in stream order, 1 for an anomaly or 0 for normal.
            y_pred (Iterable[float]): Probabilities of an anomaly in [0, 1], in stream order.

        Raises:
            ValueError: If the lengths differ, any label is not 0 or 1, or any
                probability is not finite or lies outside [0, 1]. Invalid
                batches leave the metric unchanged.

        Returns:
            BrierScoreMetric: The metric itself.
        """
        yt, yp = _binary_probability_batch(y_true, y_pred)
        positives = int(yt.sum())
        self.squared_error_sum_ += float(np.square(yp - yt).sum())
        self.count_ += len(yt)
        self.positives_ += positives
        self.negatives_ += len(yt) - positives
        return self

    def get(self) -> float:
        """Return the mean squared error, or 0.0 for an empty stream.

        Returns:
            float: The current Brier score.
        """
        return self.squared_error_sum_ / self.count_ if self.count_ else 0.0

    def has_both_classes(self) -> bool:
        """Checks if both classes (0 and 1) have been observed.

        Returns:
            bool: True if both classes are present, False otherwise.
        """
        return self.positives_ > 0 and self.negatives_ > 0


class ExpectedCalibrationErrorMetric(BaseMetric):
    """Expected calibration error for binary anomaly probabilities.

    Labels use 1 for anomalies and 0 for normal instances. Predictions give
    anomaly probabilities. Each fixed, equal-width bin compares its mean
    probability with its fraction of anomalies. The score weights each
    absolute difference by the bin's fraction of the stream.

    Bin k covers [k / num_bins, (k + 1) / num_bins). The final bin includes
    1.0. Empty bins contribute zero. An empty stream returns 0.0.
    Lower scores mean better calibration. Scores range from 0 to 1.

    Counts, label sums, and probability sums use O(num_bins) storage.
    Updates take O(log(num_bins)) time. Reading the score takes O(num_bins)
    time. These costs do not grow with the stream.

    Args:
        num_bins (int): Number of equal-width probability bins (Default=10).

    Raises:
        ValueError: If num_bins is less than 1.
    """

    def __init__(self, num_bins: int = 10) -> None:
        if num_bins < 1:
            raise ValueError("num_bins must be a positive integer.")
        super().__init__()
        self.num_bins = num_bins
        self.counts_ = np.zeros(num_bins, dtype=np.int64)
        self.label_sums_ = np.zeros(num_bins, dtype=np.float64)
        self.probability_sums_ = np.zeros(num_bins, dtype=np.float64)
        self._edges = np.arange(1, num_bins, dtype=np.float64) / num_bins
        self.count_ = 0
        self.positives_ = 0
        self.negatives_ = 0

    def update(self, y_true: int, y_pred: float) -> None:
        """Record one binary label and anomaly probability.

        Args:
            y_true (int): True label, 1 for an anomaly or 0 for normal.
            y_pred (float): Probability of an anomaly in [0, 1].

        Raises:
            ValueError: If the label is not 0 or 1, or the probability
                is not finite or lies outside [0, 1]. Invalid pairs leave
                the metric unchanged.
        """
        _validate_binary_probability(y_true, y_pred)
        index = int(np.searchsorted(self._edges, y_pred, side="right"))
        self.counts_[index] += 1
        self.label_sums_[index] += float(y_true)
        self.probability_sums_[index] += float(y_pred)
        self.count_ += 1
        if y_true == 1:
            self.positives_ += 1
        else:
            self.negatives_ += 1

    def update_batch(
        self, y_true: Iterable[int], y_pred: Iterable[float]
    ) -> ExpectedCalibrationErrorMetric:
        """Record batches of binary labels and anomaly probabilities in vectorized form.

        Args:
            y_true (Iterable[int]): True labels in stream order, 1 for an anomaly or 0 for normal.
            y_pred (Iterable[float]): Probabilities of an anomaly in [0, 1], in stream order.

        Raises:
            ValueError: If the lengths differ, any label is not 0 or 1, or any
                probability is not finite or lies outside [0, 1]. Invalid
                batches leave the metric unchanged.

        Returns:
            ExpectedCalibrationErrorMetric: The metric itself.
        """
        yt, yp = _binary_probability_batch(y_true, y_pred)
        indices = np.searchsorted(self._edges, yp, side="right")
        positives = int(yt.sum())
        self.counts_ += np.bincount(indices, minlength=self.num_bins)
        self.label_sums_ += np.bincount(indices, weights=yt, minlength=self.num_bins)
        self.probability_sums_ += np.bincount(indices, weights=yp, minlength=self.num_bins)
        self.count_ += len(yt)
        self.positives_ += positives
        self.negatives_ += len(yt) - positives
        return self

    def get(self) -> float:
        """Return the calibration error, or 0.0 for an empty stream.

        Returns:
            float: The weighted absolute calibration error across bins.
        """
        if not self.count_:
            return 0.0
        return float(np.abs(self.label_sums_ - self.probability_sums_).sum() / self.count_)

    def has_both_classes(self) -> bool:
        """Checks if both classes (0 and 1) have been observed.

        Returns:
            bool: True if both classes are present, False otherwise.
        """
        return self.positives_ > 0 and self.negatives_ > 0


class _ConfusionMatrixMetric(BaseMetric, metaclass=ABCMeta):
    """Base class for binary classification metrics backed by O(1) confusion counts.

    Args:
        threshold (float or None): Scores at or above this value predict anomaly label 1. None expects 0/1 predictions (Default=None).
    """

    def __init__(self, threshold: float | None = None) -> None:
        super().__init__()
        self.threshold = threshold
        self.tp_ = 0
        self.tn_ = 0
        self.fp_ = 0
        self.fn_ = 0

    def update(self, y_true: int, y_pred: float) -> None:
        """Records one binary label and prediction (or thresholded score) in constant time.

        Args:
            y_true (int): True label, 1 for an anomaly or 0 for normal.
            y_pred (float): Binary prediction, or anomaly score when ``threshold`` is set.

        Raises:
            ValueError: If ``y_true`` is not 0/1, or ``y_pred`` is not 0/1 when ``threshold`` is None.
        """
        if y_true not in (0, 1):
            raise ValueError(_BINARY_LABEL_ERROR)
        if self.threshold is None:
            if y_pred not in (0, 1):
                raise ValueError("y_pred must be 0 or 1 when threshold is None.")
            predicted = y_pred == 1
        else:
            predicted = y_pred >= self.threshold

        if y_true == 1:
            if predicted:
                self.tp_ += 1
            else:
                self.fn_ += 1
        elif predicted:
            self.fp_ += 1
        else:
            self.tn_ += 1

    def update_batch(
        self, y_true: Iterable[int], y_pred: Iterable[float]
    ) -> _ConfusionMatrixMetric:
        """Records batches of binary labels and predictions or scores in vectorized form."""
        tp, fp, fn, tn = _confusion_counts_batch(y_true, y_pred, self.threshold)
        self.tp_ += tp
        self.fp_ += fp
        self.fn_ += fn
        self.tn_ += tn
        return self

    def has_both_classes(self) -> bool:
        """Checks if both classes (0 and 1) have been observed in the recorded labels.

        Returns:
            bool: True if both classes are present, False otherwise.
        """
        return (self.tp_ + self.fn_) > 0 and (self.tn_ + self.fp_) > 0


class PrecisionMetric(_ConfusionMatrixMetric):
    """Binary precision over a stream using constant memory and constant work per update.

    Precision is ``TP / (TP + FP)`` for the anomaly class (1). With the default ``threshold=None``,
    ``y_pred`` must be 0 or 1. To pass anomaly scores, set ``threshold`` so scores at or above it
    predict an anomaly (1). Calling ``get()`` before any updates or with no positive predictions
    returns ``0.0``.

    Args:
        threshold (float or None): The score at or above which an instance is predicted anomalous. None expects 0/1 predictions (Default=None).

    Examples:
        >>> from pysad.evaluation import PrecisionMetric
        >>> metric = PrecisionMetric(threshold=0.5)
        >>> _ = metric.update_batch([1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.1])
        >>> metric.get()
        0.75
    """

    def get(self) -> float:
        """Returns current precision without changing the counts."""
        predicted_pos = self.tp_ + self.fp_
        return self.tp_ / predicted_pos if predicted_pos else 0.0


class RecallMetric(_ConfusionMatrixMetric):
    """Binary recall over a stream using constant memory and constant work per update.

    Recall is ``TP / (TP + FN)`` for the anomaly class (1). With the default ``threshold=None``,
    ``y_pred`` must be 0 or 1. To pass anomaly scores, set ``threshold`` so scores at or above it
    predict an anomaly (1). Calling ``get()`` before any updates or with no true anomalies
    returns ``0.0``.

    Args:
        threshold (float or None): The score at or above which an instance is predicted anomalous. None expects 0/1 predictions (Default=None).

    Examples:
        >>> from pysad.evaluation import RecallMetric
        >>> metric = RecallMetric(threshold=0.5)
        >>> _ = metric.update_batch([1, 1, 1, 1, 0], [0.9, 0.8, 0.7, 0.2, 0.1])
        >>> metric.get()
        0.75
    """

    def get(self) -> float:
        """Returns current recall without changing the counts."""
        positives = self.tp_ + self.fn_
        return self.tp_ / positives if positives else 0.0


class F1Metric(_ConfusionMatrixMetric):
    """Binary F1 score over a stream using constant memory and constant work per update.

    F1 is ``2 * TP / (2 * TP + FP + FN)`` for the anomaly class (1). With ``threshold=None``,
    ``y_pred`` must be 0 or 1. With a threshold, scores at or above it predict an anomaly (1).
    ``get()`` returns ``0.0`` before any updates or when the denominator is zero, matching
    scikit-learn with ``zero_division=0``.

    Args:
        threshold (float or None): The score at or above which an instance is predicted anomalous. None expects 0/1 predictions (Default=None).

    Examples:
        >>> from pysad.evaluation import F1Metric
        >>> metric = F1Metric(threshold=0.5)
        >>> _ = metric.update_batch([1, 1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.2, 0.6, 0.1])
        >>> metric.get()
        0.75
    """

    def get(self) -> float:
        """Returns the current F1 score, or 0.0 if its denominator is zero."""
        denominator = 2 * self.tp_ + self.fp_ + self.fn_
        return 2 * self.tp_ / denominator if denominator else 0.0


class BalancedAccuracyMetric(_ConfusionMatrixMetric):
    """Mean recall across the true classes in a binary stream using constant memory.

    With both true classes present, the result is the mean of sensitivity and specificity. With
    one true class present, the result is its recall, matching scikit-learn's
    ``balanced_accuracy_score``. Before any updates, ``get()`` returns ``0.0``.

    Args:
        threshold (float or None): Scores at or above this value predict an anomaly (1). None requires 0/1 predictions (Default=None).
    """

    def get(self) -> float:
        """Returns balanced accuracy without changing the counts."""
        positives = self.tp_ + self.fn_
        negatives = self.tn_ + self.fp_
        if not positives:
            return self.tn_ / negatives if negatives else 0.0
        if not negatives:
            return self.tp_ / positives
        return (self.tp_ / positives + self.tn_ / negatives) / 2.0


class MatthewsCorrelationMetric(_ConfusionMatrixMetric):
    """Matthews correlation coefficient for binary labels and predictions using constant memory.

    The result ranges from -1 for opposite predictions to 1 for perfect predictions. Zero means no
    correlation. An empty stream or a zero denominator returns ``0.0``.

    Args:
        threshold (float or None): Scores at or above this value predict anomaly label 1. None requires predictions of 0 or 1 (Default=None).
    """

    def get(self) -> float:
        """Returns the correlation without changing the counts."""
        denominator = (
            (self.tp_ + self.fp_)
            * (self.tp_ + self.fn_)
            * (self.tn_ + self.fp_)
            * (self.tn_ + self.fn_)
        )
        if denominator == 0:
            return 0.0
        return (self.tp_ * self.tn_ - self.fp_ * self.fn_) / sqrt(denominator)


class AUROCMetric(BaseSKLearnMetric):
    """Area under ROC curve wrapper class for sklearn.

    Calling ``get()`` before any samples have been recorded, or when fewer than two distinct classes are present in the recorded labels, raises a :class:`ValueError`.
    """

    def _evaluate(self, y_true: list[int], y_pred: list[float]) -> float:
        if len(set(y_true)) <= 1:
            raise ValueError(_AUROC_CLASS_ERROR)
        return cast(float, roc_auc_score(y_true, y_pred))


class TimeDecayedAUROCMetric(BaseSKLearnMetric):
    r"""Area under the ROC curve with exponential weights in stream order.

    Observation i has weight ``decay_factor ** (n - 1 - i)`` after n updates.
    Each positive-negative comparison uses the product of both weights.
    Tied scores count as half a correct comparison. Higher scores mean more
    anomalous instances. A decay factor of 1 gives ordinary AUROC.
    If fewer than two classes exist, ``get()`` raises ``ValueError``.

    Dawid defines prequential evaluation :cite:`dawid1984prequential`.
    This metric adds exponential observation weights to standard AUROC.
    Dawid does not define this weighting formula. Score each instance before
    training on it to keep evaluation prequential.

    Updates take amortized O(1) time. The metric stores all labels and scores,
    which takes O(n) memory. Reading the score takes O(n log n) time.
    Weights use each class's latest observation as their time origin.
    This rescaling preserves AUROC and avoids losing a class to underflow
    during long gaps. Very old observations can still underflow to zero.

    Args:
        decay_factor (float): Weight multiplier per new observation, in
            (0, 1]. Smaller values give recent observations more weight
            (Default=0.99).
    """

    def __init__(self, decay_factor: float = 0.99) -> None:
        if not 0.0 < decay_factor <= 1.0:
            raise ValueError("decay_factor must be in (0, 1].")
        super().__init__()
        self.decay_factor = decay_factor
        self._rust_engine = (
            _kernels.TimeDecayedAurocEngine(decay_factor=float(decay_factor))
            if _kernels.should_use_rust(None, _kernels.TimeDecayedAurocEngine)
            else None
        )

    def update(self, y_true: int, y_pred: float) -> TimeDecayedAUROCMetric:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            self._rust_engine.update(int(y_true), float(y_pred))
            return self
        if self._rust_engine is not None:
            self._rust_engine.update(int(y_true), float(y_pred))
        super().update(y_true, y_pred)
        return self

    def update_batch(
        self, y_true: Iterable[int], y_pred: Iterable[float]
    ) -> TimeDecayedAUROCMetric:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            yt_arr = (
                y_true
                if isinstance(y_true, np.ndarray)
                else np.asarray(list(y_true), dtype=np.int64)
            )
            yp_arr = (
                y_pred
                if isinstance(y_pred, np.ndarray)
                else np.asarray(list(y_pred), dtype=np.float64)
            )
            if yt_arr.dtype.kind == "b":
                yt_arr = yt_arr.astype(np.int64)
            elif yt_arr.dtype != np.int64:
                yt_arr = np.asarray(yt_arr, dtype=np.int64)
            self._rust_engine.update_batch(yt_arr, np.asarray(yp_arr, dtype=np.float64))
            return self
        if self._rust_engine is not None:
            yt_arr = np.asarray(
                list(y_true) if not isinstance(y_true, np.ndarray) else y_true, dtype=np.int64
            )
            yp_arr = np.asarray(
                list(y_pred) if not isinstance(y_pred, np.ndarray) else y_pred, dtype=np.float64
            )
            self._rust_engine.update_batch(yt_arr, yp_arr)
        super().update_batch(y_true, y_pred)
        return self

    def has_both_classes(self) -> bool:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return bool(self._rust_engine.has_both_classes())
        return super().has_both_classes()

    def get(self) -> float:
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            return float(self._rust_engine.get())
        res_py = super().get()
        if self._rust_engine is not None:
            res_rs = float(self._rust_engine.get())
            assert abs(res_rs - res_py) <= 1e-10
            return res_rs
        return res_py

    def _evaluate(self, y_true: list[int], y_pred: list[float]) -> float:
        classes = set(y_true)
        if not classes <= {0, 1}:
            raise ValueError(_BINARY_LABEL_ERROR)
        if len(classes) < 2:
            raise ValueError(_AUROC_CLASS_ERROR)
        labels = np.asarray(y_true)
        positions = np.arange(len(y_true))
        weights = np.empty(len(y_true), dtype=np.float64)
        for label in (0, 1):
            mask = labels == label
            class_positions = positions[mask]
            weights[mask] = self.decay_factor ** (class_positions[-1] - class_positions)
        return cast(float, roc_auc_score(y_true, y_pred, sample_weight=weights))


class AUPRMetric(BaseSKLearnMetric):
    """Area under PR curve wrapper class for sklearn.

    Calling ``get()`` before any samples have been recorded raises a :class:`ValueError`.
    """

    def _evaluate(self, y_true: list[int], y_pred: list[float]) -> float:
        if not y_true:
            raise ValueError("No samples recorded. PR AUC score is not defined in that case.")
        return cast(float, average_precision_score(y_true, y_pred))


class LogLossMetric(BaseMetric):
    r"""Prequential logarithmic loss metric for probability evaluation :cite:`cesabianchi2001worst`.

    Computes the running logarithmic loss (binary cross-entropy) of predicted anomaly
    probabilities with respect to observed binary ground truth classes. For each instance
    :math:`(y_t, p_t)` where :math:`y_t \in \{0, 1\}` and :math:`p_t \in [0, 1]`,
    the loss is:

    .. math::

        \ell(y_t, p_t) = -\left[ y_t \ln(p_t) + (1 - y_t) \ln(1 - p_t) \right]

    Lower loss indicates better calibration and prediction quality, with 0.0
    representing perfect prediction.

    Probabilities are clipped to :math:`[\epsilon, 1 - \epsilon]` to ensure numerical
    stability and finite loss when :math:`p_t \in \{0, 1\}`. Updates execute in
    :math:`\mathcal{O}(1)` time and memory.

    Args:
        eps (float): Epsilon clipping factor to bound probabilities away from 0 and 1. (Default=1e-15).
    """

    def __init__(self, eps: float = 1e-15) -> None:
        if np.isnan(eps) or eps <= 0.0 or eps >= 0.5 or (1.0 - float(eps) >= 1.0):
            raise ValueError(
                "eps must be strictly between 0 and 0.5, and 1.0 - eps must be strictly less than 1.0."
            )
        super().__init__()
        self.eps = float(eps)
        self.total_loss_: float = 0.0
        self.count_: int = 0
        self.positives_ = 0
        self.negatives_ = 0

    def update(self, y_true: int, y_pred: float) -> LogLossMetric:
        """Updates the metric with given true class and predicted anomaly probability.

        Args:
            y_true (int): Ground truth class. Either 1 or 0.
            y_pred (float): Predicted anomaly probability in [0, 1].

        Raises:
            ValueError: If `y_true` is not 0 or 1, or `y_pred` is outside [0, 1] or NaN.

        Returns:
            LogLossMetric: The metric itself.
        """
        if y_true not in (0, 1):
            raise ValueError(_BINARY_LABEL_ERROR)
        yp = float(y_pred)
        if not (0.0 <= yp <= 1.0):
            raise ValueError("y_pred must be a probability between 0 and 1.")

        p = min(max(yp, self.eps), 1.0 - self.eps)
        loss = -np.log(p) if y_true == 1 else -np.log(1.0 - p)

        self.total_loss_ += float(loss)
        self.count_ += 1
        if y_true == 1:
            self.positives_ += 1
        else:
            self.negatives_ += 1
        return self

    def update_batch(self, y_true: Iterable[int], y_pred: Iterable[float]) -> LogLossMetric:
        """Updates the metric with batches of true classes and predicted anomaly probabilities in vectorized form.

        Args:
            y_true (Iterable[int]): Ground truth classes in stream order. Each is 1 or 0.
            y_pred (Iterable[float]): Predicted anomaly probabilities in [0, 1], in stream order.

        Raises:
            ValueError: If the lengths differ, any `y_true` is not 0 or 1, or any
                `y_pred` is outside [0, 1] or NaN. Invalid batches leave the metric unchanged.

        Returns:
            LogLossMetric: The metric itself.
        """
        yt, yp = _binary_probability_batch(
            y_true, y_pred, "y_pred must be a probability between 0 and 1."
        )
        p = np.clip(yp, self.eps, 1.0 - self.eps)
        positives = int(yt.sum())
        self.total_loss_ += float(-np.log(np.where(yt == 1, p, 1.0 - p)).sum())
        self.count_ += len(yt)
        self.positives_ += positives
        self.negatives_ += len(yt) - positives
        return self

    def get(self) -> float | None:
        """Gets the running average logarithmic loss.

        Returns:
            float | None: The current running log loss, or None if no instances have been evaluated.
        """
        if self.count_ == 0:
            return None
        return self.total_loss_ / self.count_

    def has_both_classes(self) -> bool:
        """Checks if both classes (0 and 1) have been observed.

        Returns:
            bool: True if both classes are present, False otherwise.
        """
        return self.positives_ > 0 and self.negatives_ > 0
